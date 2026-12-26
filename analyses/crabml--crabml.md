# crabml: optymalizacje inference w historii commitów

| | |
| --- | --- |
| Repozytorium | [crabml/crabml](https://github.com/crabml/crabml) |
| Kategoria w katalogu | Lokalne inference na CPU i GPU |
| Przeanalizowany HEAD | [`db55e53884a4`](https://github.com/crabml/crabml/commit/db55e53884a4740e0cd68e208c0ec4b3892bc97b) z 2025-01-04 |
| Historia | 2023-09-10 – 2025-01-04: 243 commity w historii głównej (first-parent) |
| Przegląd | 219 przejrzanych po opisie, 24 pominięte automatycznie (tylko docs, CI, testy), 81 związanych z wydajnością, 81 przeczytanych w całości |
| Data analizy | 2026-12-05 |

## Najważniejsze wnioski

- Rdzeniem silnika jest GEMV na skwantyzowanych blokach GGUF z aktywacjami kwantyzowanymi w locie do 8 bitów i iloczynem liczonym na liczbach całkowitych ([T1. Kwantyzacja aktywacji w locie i całkowity iloczyn na blokach GGUF](#t1-kwantyzacja-aktywacji-w-locie-i-całkowity-iloczyn-na-blokach-gguf)). Na ARM liczy go kernel z instrukcją SDOT ([T2. Kernele NEON z SDOT dla bloków Q8_0 i Q4](#t2-kernele-neon-z-sdot-dla-bloków-q8_0-i-q4)). Te dwie zmiany z lutego 2024 zbiegają się z jedynym ciągiem pomiarów w historii: od „3b q8_0 3.3t/s” (PR #7, 2023-10) do „13tok/s on 3b q8_0 llama now” (PR #30, 2024-02), bez podanego sprzętu.
- Dla unpolar najciekawszy jest drobny szczegół alokacji: crabml rezerwuje KV cache na cały kontekst, ale nie zapisuje zer, więc pamięć fizyczna rośnie z liczbą zapisanych tokenów ([T5. KV cache prealokowany bez zerowania pamięci](#t5-kv-cache-prealokowany-bez-zerowania-pamięci)). llama.cpp b12110 robi odwrotnie: zaraz po `vm_allocate` zeruje cały bufor KV `memset`em, co na iOS od startu wlicza 12,6 MB do `phys_footprint`.
- Batched prefill jest w crabml przygotowany w prymitywach, ale nigdy nie został włączony: `prefill` w HEAD woła `forward` token po tokenie, a w repozytorium nie ma maski przyczynowej ([T9. Wymiar batch w prymitywach bez włączonego batched prefill](#t9-wymiar-batch-w-prymitywach-bez-włączonego-batched-prefill)).
- Wybór ścieżki SIMD tylko przez `RUSTFLAGS` w czasie kompilacji, bez joba CI z tymi flagami, kosztował cztery okresy, w których build AVX2 się nie kompilował (najdłuższy 223 dni), oraz błędy wyników, z których część jest w HEAD ([T10. Kernele AVX2 i wybór ścieżki SIMD w czasie kompilacji](#t10-kernele-avx2-i-wybór-ścieżki-simd-w-czasie-kompilacji)).
- Kilka przyspieszeń kupiono dokładnością, co widać w poluzowanych tolerancjach testów: tablice `exp` i GELU indeksowane bitami f16 ([T11. Tablice exp i GELU indeksowane bitami f16 oraz tańszy RoPE](#t11-tablice-exp-i-gelu-indeksowane-bitami-f16-oraz-tańszy-rope)) i akumulacja attention w f16 ([T7. Attention na f16 KV: iloczyn skalarny dla Q i K, FMA dla P i V](#t7-attention-na-f16-kv-iloczyn-skalarny-dla-q-i-k-fma-dla-p-i-v)).
- Dla unpolar częściowo pasują T5 oraz, poza Apple, backendy WebGPU (T14) i Vulkan (T15). Pozostałe techniki llama.cpp już ma w lepszej postaci albo dotyczą formatów poniżej Q8_0 lub generowania tokenów.

## Architektura w skrócie

crabml to silnik inference LLM w Rust (toolchain nightly, `#![feature(portable_simd)]`), czytający modele GGUF. Kod jest w pięciu crate'ach:

- **`crabml-core`**: parser GGUF i loader przez `mmap` (`gguf.rs`), trait `Tensor` (`tensor/api.rs`) i backend CPU (`cpu/`): bufory dla każdego formatu (`cpu/buf/buf_*.rs`), prymitywy (`cpu/primitives/*.rs`), własna pula wątków (`cpu/thread_pool.rs`), helpery SIMD dla aarch64 i x86_64 (`cpu/archutil/`), metryki czasu (`tensor/metrics.rs`).
- **`crabml-llama2`**: model napisany raz jako `Llama2Runner<T: Tensor>` dla architektur Llama, Gemma, Qwen2 i Phi2 (`llama2.rs`), loader wag (`model.rs`), sampler i czat.
- **`crabml-wgpu`** i **`crabml-vulkan`**: backendy GPU z shaderami WGSL i GLSL, tylko f32.
- **`crabml-cli`**: wybór urządzenia `cpu` albo `wgpu`, liczba wątków `-T` (domyślnie 2), `--mlock`, tryb czatu.

Hot path na CPU w HEAD:

1. `prefill` tokenizuje prompt i dla każdego tokena woła `forward(&[token], pos)`.
2. `forward_llama` dla każdej warstwy: `rms_norm`, trzy `matmul_vec` (Q, K, V), RoPE, zapis K i V do KV cache przez `concatenate`, attention przez dwa `batch_matmul` na f16, `matmul_vec` dla wyjścia attention, FFN z trzema `matmul_vec` i SiLU.
3. `matmul_vec` (`gemv_dense_2d_2d`) kwantyzuje aktywacje do formatu partnera wag i dzieli wynik między wątki puli; tylko ta operacja jest wielowątkowa.
4. Logity liczy `matmul_vec` na ostatnim wierszu; sampler używa tablicy `exp`.

Dwa podpisy autorów (flaneur i Li Yazhou) mają razem 191 z 243 commitów historii głównej; formaty kwantyzacji i kernele x86 dodawali też współautorzy. Najwięcej optymalizacji powstało między lutym a kwietniem 2024. Od maja 2024 przybył backend Vulkan, a od października 2024 do stycznia 2025 tylko poprawki i kernele SIMD dla kolejnych formatów. Silnik nie ma serwera ani batchowania wielu żądań.

## Przydatność dla unpolar

| Technika | Ocena | Dlaczego |
| --- | --- | --- |
| [T1. Kwantyzacja aktywacji w locie i całkowity iloczyn na blokach GGUF](#t1-kwantyzacja-aktywacji-w-locie-i-całkowity-iloczyn-na-blokach-gguf) | brak | ggml w llama.cpp już kwantyzuje aktywacje raz na `mul_mat` do `vec_dot_type` (Q8_0 dla wag Q8_0) i zaokrągla do najbliższej, a crabml obcina |
| [T2. Kernele NEON z SDOT dla bloków Q8_0 i Q4](#t2-kernele-neon-z-sdot-dla-bloków-q8_0-i-q4) | brak | `ggml_vec_dot_q8_0_q8_0` w b12110 ma ten sam wzorzec `vdotq_s32`, a do tego ścieżkę i8mm (`vmmlaq_s32`) i `tinyBLAS_Q0_ARM` dla prefillu |
| [T3. Wagi bez kopiowania z pliku mmap](#t3-wagi-bez-kopiowania-z-pliku-mmap) | brak | unpolar już ładuje wagi przez `mmap` (`load_mode = MMAP`; zmapowane wagi to 1,0 MB budżetu iOS) |
| [T4. Pula wątków ze spin-wait i podział GEMV na kafle po 16 wierszy](#t4-pula-wątków-ze-spin-wait-i-podział-gemv-na-kafle-po-16-wierszy) | brak | pula ggml ma spin-barierę i dynamiczny podział kafli przez licznik `current_chunk`; statyczny podział crabml jest słabszy |
| [T5. KV cache prealokowany bez zerowania pamięci](#t5-kv-cache-prealokowany-bez-zerowania-pamięci) | częściowa | llama.cpp b12110 zeruje `memset`em cały bufor KV zaraz po `vm_allocate`, więc 12,6 MB KV wlicza się do `phys_footprint` od startu; bez tego strony dochodziłyby z użyciem, ale zysk zależy od najdłuższego promptu w procesie |
| [T6. KV cache w f16 z konwersją przy zapisie](#t6-kv-cache-w-f16-z-konwersją-przy-zapisie) | brak | f16 to domyślny typ KV w llama.cpp; unpolar już go używa |
| [T7. Attention na f16 KV: iloczyn skalarny dla Q i K, FMA dla P i V](#t7-attention-na-f16-kv-iloczyn-skalarny-dla-q-i-k-fma-dla-p-i-v) | brak | attention w 6 warstwach `qwen35` liczy ggml własnymi kernelami; nie ma tu czego przenosić |
| [T8. GQA i MQA bez powielania K i V](#t8-gqa-i-mqa-bez-powielania-k-i-v) | brak | ggml obsługuje GQA przez rozgłaszanie wymiaru głów w `mul_mat`, bez kopii |
| [T9. Wymiar batch w prymitywach bez włączonego batched prefill](#t9-wymiar-batch-w-prymitywach-bez-włączonego-batched-prefill) | brak | llama.cpp już liczy prefill w ubatchach z maską i logitami tylko dla żądanych pozycji; crabml tego nie włączył |
| [T10. Kernele AVX2 i wybór ścieżki SIMD w czasie kompilacji](#t10-kernele-avx2-i-wybór-ścieżki-simd-w-czasie-kompilacji) | brak | Kernele AVX2 crabml nie wnoszą nic ponad to, co ggml już ma dla x86 na Windowsie i Linuksie. |
| [T11. Tablice exp i GELU indeksowane bitami f16 oraz tańszy RoPE](#t11-tablice-exp-i-gelu-indeksowane-bitami-f16-oraz-tańszy-rope) | brak | przybliżenie przez f16 wymagało w crabml tolerancji testów 1e-3 do 1e-1, a różnica między platformami zużywa już 9,675e-03 z budżetu 0,01 |
| [T12. Formaty wag GGUF i skalarne kernele K-quants](#t12-formaty-wag-gguf-i-skalarne-kernele-k-quants) | brak | unpolar używa tylko Q8_0; formaty poniżej Q8_0 są zabronione (D20 MODEL-04) |
| [T13. Czat z KV cache zachowanym między turami](#t13-czat-z-kv-cache-zachowanym-między-turami) | brak | unpolar już dekoduje stan elementu raz i kopiuje go dla pytania (`llama_memory_seq_cp`); nie prowadzi rozmowy |
| [T14. Backend WebGPU i jeden kod modelu dla wszystkich backendów](#t14-backend-webgpu-i-jeden-kod-modelu-dla-wszystkich-backendów) | częściowa | Backend WebGPU jest drogą do przeglądarek; llama.cpp ma własny backend WebGPU, więc z crabml zostaje tylko wzorzec jednego kodu modelu i zysk jest pośredni. |
| [T15. Backend Vulkan z prekompilowanymi pipeline'ami i push constants](#t15-backend-vulkan-z-prekompilowanymi-pipelineami-i-push-constants) | częściowa | Prekompilowane pipeline'y Vulkana z push constants dotyczą Windowsa, Linuksa i Androida; to wzorzec do porównania z backendem Vulkan llama.cpp, bez pomiarów w commitach. |
| [T16. Metryki czasu per operator i per wątek](#t16-metryki-czasu-per-operator-i-per-wątek) | brak | narzędzie diagnostyczne, nie zmienia czasu ani pamięci |

## Oś czasu optymalizacji

- **2023-09 – 2023-10: start.** Parser GGUF i loader przez `mmap` ([`086626114ec2`](https://github.com/crabml/crabml/commit/086626114ec276e718d2335b45a8afb797966c88)), pierwszy format Q8_0 czytany bez kopii, ale „dog slow” ([`504870fe99a4`](https://github.com/crabml/crabml/commit/504870fe99a4f5f4f7506179112895192ff3f79e)), GEMV na `std::simd` z wynikiem „3b q8_0 3.3t/s” ([`8ce631861815`](https://github.com/crabml/crabml/commit/8ce631861815e5b0bbf448016508eab7da162f60)). Próba aktywacji w f16 ([`a3ba4c9e9a46`](https://github.com/crabml/crabml/commit/a3ba4c9e9a46634031daa475af436ed3d90ea252)) i dwie wycofane próby grafu obliczeń ([`4e7c360a7af2`](https://github.com/crabml/crabml/commit/4e7c360a7af2b21b00db4cb77c9241534d9d89f6), [`7bc47a146b11`](https://github.com/crabml/crabml/commit/7bc47a146b1104e9b322883fa7645d225335debd)).
- **2023-11 – 2024-01: abstrakcja backendu i WebGPU.** Trait `Tensor` ([`c354038d2fa4`](https://github.com/crabml/crabml/commit/c354038d2fa498fca045857dc62a846cb37db884)), backend wgpu od szkicu ([`f04b06f30788`](https://github.com/crabml/crabml/commit/f04b06f307884e8910277b6bb0e803ed6744fa18)) do GEMV na `vec4` ([`0cbf2b9d9dcb`](https://github.com/crabml/crabml/commit/0cbf2b9d9dcbbf66d45d298c3f64be098f9e8ca6)), ujednolicona dekwantyzacja, po której tylko GEMV dotyka skwantyzowanych buforów ([`0737ac7097f7`](https://github.com/crabml/crabml/commit/0737ac7097f7de20d0702e674381cb5ba9f9a54d)).
- **2024-02: kwantyzacja aktywacji i SDOT.** Aktywacje kwantyzowane do Q8_0 ([`bbc782e820c9`](https://github.com/crabml/crabml/commit/bbc782e820c930437c573f4fcec160cb08604667)), kernel NEON z `vdotq_s32` ([`d100fde25e10`](https://github.com/crabml/crabml/commit/d100fde25e1031d71e76fe7738253f44048c02a2)), „13tok/s on 3b q8_0 llama now” ([`bee56097b625`](https://github.com/crabml/crabml/commit/bee56097b6256d532ddef016aa22610b67ccf3be)), tablica `exp` i tańszy RoPE ([`1c7f2b940cd8`](https://github.com/crabml/crabml/commit/1c7f2b940cd89135e1c0f4c6be630242e9f08c8a)), pierwszy kernel AVX2 ([`2d46b237ca7a`](https://github.com/crabml/crabml/commit/2d46b237ca7aec7f3d9c1a55edb65f8132f8d13e)).
- **2024-03: najgęstszy miesiąc.** Formaty od Q4_0 do Q5_K, reguła `vec_dot_rhs_dtype` ([`205e519a95fc`](https://github.com/crabml/crabml/commit/205e519a95fc9f5e00f2b82921b75583751dc6c3)), KV cache w f16 ([`79bedbf8f6eb`](https://github.com/crabml/crabml/commit/79bedbf8f6eb7f49d42523f4aa2c17c38026efa3)), GQA bez powielania i „gemma-2b-q8_0 at 18tok/s” ([`3cfc534b58b2`](https://github.com/crabml/crabml/commit/3cfc534b58b25f2ae52da13bdf9a5d70e5b8dd3b)), KV cache head-major z prealokacją ([`347327056176`](https://github.com/crabml/crabml/commit/3473270561762a6669d25e769ce7cd724cbf651d)) i alokacją bez zapisu ([`bed263a1c09b`](https://github.com/crabml/crabml/commit/bed263a1c09b495bca17334aaa2f3540f610233a), [`f2ed42861480`](https://github.com/crabml/crabml/commit/f2ed4286148041c9f9bac233758770fdf9cf061b)), attention przez FMA ([`322bb684aefe`](https://github.com/crabml/crabml/commit/322bb684aefec6243a739c14b3af16a362995d7c)), wymiar batch w prymitywach i modelu ([`d70946a4877b`](https://github.com/crabml/crabml/commit/d70946a4877bdbc154f514df12eecb2fcc4bc22e), [`c52c2ba12a5c`](https://github.com/crabml/crabml/commit/c52c2ba12a5c5c24199883c1c975b624fb5c704b)), kafel 16 ([`1752007e4fe6`](https://github.com/crabml/crabml/commit/1752007e4fe662f8eb1f62765df61d5a2a87b270)), własna pula wątków ([`1cd4f227f5cb`](https://github.com/crabml/crabml/commit/1cd4f227f5cb1cf460b6901f5a6590e17029fe88)).
- **2024-04: porządki.** Kwantyzacja przez `std::simd` ([`6959a8acaf53`](https://github.com/crabml/crabml/commit/6959a8acaf533a2097f4ace1332a4d234c91634f)), NEON dla Q4_0 i Q4_1 ([`62ea10baf23a`](https://github.com/crabml/crabml/commit/62ea10baf23a81d0771077977e066860ab2bf4fb), [`baada0bdbb3a`](https://github.com/crabml/crabml/commit/baada0bdbb3a283fbff0d3a841f62948460c937b)), czat z KV cache między turami ([`57b0fd1eb1d3`](https://github.com/crabml/crabml/commit/57b0fd1eb1d3be7d26b285d1f2c1769b355bd72e)), `--mlock`. Dalej głównie obsługa modeli (Qwen, Llama 3, Phi-2).
- **2024-05 – 2024-08: Vulkan.** Szkielet ([`194609e88b10`](https://github.com/crabml/crabml/commit/194609e88b107b37220bf439031737a906877fac)), push constants ([`76febc18e908`](https://github.com/crabml/crabml/commit/76febc18e9087aac44264b9d9efe4c1685bbad97)), shadery przepisane z WGSL, test modelu przechodzi ([`ae564f6e9dc3`](https://github.com/crabml/crabml/commit/ae564f6e9dc31caf69314f5cbcf0595f1c3eea52)).
- **2024-10 – 2025-01: utrzymanie.** Naprawa builda AVX2 po 223 dniach ([`a9db7974fc7e`](https://github.com/crabml/crabml/commit/a9db7974fc7e99686cbca1054003f54645f0ea3c)), job CI z AVX2 ([`404981de322d`](https://github.com/crabml/crabml/commit/404981de322d9c108aaa0d4983998b2318a8ad7b)), AVX2 dla Q4_0 ([`a8615ea2abcf`](https://github.com/crabml/crabml/commit/a8615ea2abcf25b0923c54df79dd5d9a119d5b81)), SIMD dla Q8_K oraz Q5_0 i Q5_1 ([`0151f893c2ef`](https://github.com/crabml/crabml/commit/0151f893c2ef86192bfb24fc7823779391bf0ea3), [`db55e53884a4`](https://github.com/crabml/crabml/commit/db55e53884a4740e0cd68e208c0ec4b3892bc97b)).

## Techniki

### T1. Kwantyzacja aktywacji w locie i całkowity iloczyn na blokach GGUF

![T1: Kwantyzacja aktywacji w locie i całkowity iloczyn na blokach GGUF](crabml--crabml/t1.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`0737ac7097f7`](https://github.com/crabml/crabml/commit/0737ac7097f7de20d0702e674381cb5ba9f9a54d) tylko GEMV dotyka skwantyzowanych buforów, [`bbc782e820c9`](https://github.com/crabml/crabml/commit/bbc782e820c930437c573f4fcec160cb08604667) kwantyzacja aktywacji do Q8_0 i iloczyn całkowity, [`d100fde25e10`](https://github.com/crabml/crabml/commit/d100fde25e1031d71e76fe7738253f44048c02a2) kwantyzacja przy każdym GEMV (także logity), [`5c422badf34a`](https://github.com/crabml/crabml/commit/5c422badf34a2681c96847fc1c099c5b2fefe5a6) format Q8_1, [`205e519a95fc`](https://github.com/crabml/crabml/commit/205e519a95fc9f5e00f2b82921b75583751dc6c3) reguła `vec_dot_rhs_dtype`, [`7379458930a1`](https://github.com/crabml/crabml/commit/7379458930a1e107a5d4b02c7d332616d474aa3d) format Q8_K, [`6959a8acaf53`](https://github.com/crabml/crabml/commit/6959a8acaf533a2097f4ace1332a4d234c91634f) kwantyzacja przez `std::simd`, [`41d91ed0c6f3`](https://github.com/crabml/crabml/commit/41d91ed0c6f30c981b3f2b39185b2cb9da04cc9b) Q8_1 tylko jako format pośredni |
| PR | [#27](https://github.com/crabml/crabml/pull/27), [#28](https://github.com/crabml/crabml/pull/28), [#29](https://github.com/crabml/crabml/pull/29), [#58](https://github.com/crabml/crabml/pull/58), [#69](https://github.com/crabml/crabml/pull/69), [#90](https://github.com/crabml/crabml/pull/90), [#152](https://github.com/crabml/crabml/pull/152), [#166](https://github.com/crabml/crabml/pull/166) |
| unpolar | **brak**: ggml robi to samo (kwantyzacja `src1` do `vec_dot_type` raz na `mul_mat`), a do tego zaokrągla zamiast obcinać |

**Problem.** Wagi GGUF leżą w blokach po 32 albo 256 liczb z jedną skalą na blok. Pierwsza wersja Q8_0 ([`504870fe99a4`](https://github.com/crabml/crabml/commit/504870fe99a4f5f4f7506179112895192ff3f79e), „feat: add a dog slow q8_0 quantization”) dekwantyzowała każdy element osobno przez iterator, a potem mnożyła przez aktywacje f32. Następna ([`8ce631861815`](https://github.com/crabml/crabml/commit/8ce631861815e5b0bbf448016508eab7da162f60)) rozpakowywała blok do `f32x8` i mnożyła w f32. W obu wersjach każda waga przechodziła konwersję int8 → f32 przy każdym tokenie.

**Mechanizm.**
- [`0737ac7097f7`](https://github.com/crabml/crabml/commit/0737ac7097f7de20d0702e674381cb5ba9f9a54d) („refactor: unify dequantize”, PR [#27](https://github.com/crabml/crabml/pull/27)): „only use dequantize on loading the weights for vocab_table - make all the primitives except GEMV are f32 only.” Od tej chwili tylko GEMV czyta skwantyzowane bufory; normy są dekwantyzowane przy ładowaniu.
- [`bbc782e820c9`](https://github.com/crabml/crabml/commit/bbc782e820c930437c573f4fcec160cb08604667) (PR [#28](https://github.com/crabml/crabml/pull/28), wiadomości pośrednie „allow quantize on matmul”, „success fixed the quantization”): `matmul_vec` kwantyzuje wektor aktywacji do Q8_0 raz na wywołanie (`bufb.quantize(bufa.dtype())`), a `QuantBufQ8_0::vec_dot` liczy dla bloku `Σ q_a·q_b` na liczbach całkowitych i dopiero sumę mnoży przez `d_a·d_b`. Wagi i aktywacje mają ten sam typ bufora `QuantBufQ8_0 { blocks: Cow<'a, [BlockQ8_0]> }`: wagi jako `Cow::Borrowed` z mmap, aktywacje jako `Cow::Owned`.
- [`d100fde25e10`](https://github.com/crabml/crabml/commit/d100fde25e1031d71e76fe7738253f44048c02a2) (PR [#29](https://github.com/crabml/crabml/pull/29)) usuwa flagę `quantized`; od tej chwili także klasyfikator logitów idzie przez kwantyzację aktywacji.
- [`205e519a95fc`](https://github.com/crabml/crabml/commit/205e519a95fc9f5e00f2b82921b75583751dc6c3) („refactor: specify the rhs type for vec_dot”, PR [#69](https://github.com/crabml/crabml/pull/69)) wprowadza regułę, że format aktywacji wybiera format wag (`CpuTensorBuf::vec_dot_rhs_dtype`). Powód z issue #48, napisany przez autora: „I hadn't noticed that GGML did not quantize the activation vector to q4_0 before multiplying by a q4_0 matrix. Instead, it quantized the vector to q8_0. I think it makes sense, as quantizing the activation vector to q4_0 would lose too much precision.” Pary w HEAD:
  - Q8_0, Q4_0, Q5_0 → aktywacje Q8_0: format symetryczny `x = d·q`, wystarczy `d_a·d_b·Σ q_a q_b`;
  - Q4_1, Q5_1 → Q8_1 ([`5c422badf34a`](https://github.com/crabml/crabml/commit/5c422badf34a2681c96847fc1c099c5b2fefe5a6)): wagi `x = d·q + m`, więc dochodzi składnik `m·s`, gdzie `s = d_b·Σ q_b` jest zapisane w bloku Q8_1;
  - Q2_K … Q6_K → Q8_K ([`7379458930a1`](https://github.com/crabml/crabml/commit/7379458930a1e107a5d4b02c7d332616d474aa3d)): blok 256 jak superblok K-quants, a `bsums[16]` (sumy po 16 kwantów) daje gotową korekcję minimów podbloków.
- [`6959a8acaf53`](https://github.com/crabml/crabml/commit/6959a8acaf533a2097f4ace1332a4d234c91634f) (PR [#152](https://github.com/crabml/crabml/pull/152)) przepisuje kwantyzację Q8_0 na przenośne `std::simd::f32x4`: „it seems that quantize is not that performance critical like vec_dot, so we can take advantage of stdsimd to get a better portability on `quantize`, while keeps vec_dot platform-specific”. [`41d91ed0c6f3`](https://github.com/crabml/crabml/commit/41d91ed0c6f30c981b3f2b39185b2cb9da04cc9b) (PR [#166](https://github.com/crabml/crabml/pull/166)) zostawia Q8_1 tylko jako format pośredni ze skalami f16 i bez własnego `vec_dot`.
- W HEAD: `gemv_dense_2d_2d` w `crabml-core/src/cpu/primitives/matmul_vec.rs` (kwantyzacja pod metryką `matmul_quantize_walltime`), `quantize_f32_q8_0` w `cpu/buf/buf_q8_0.rs`, reguła par w `cpu/buf/api.rs`.

**Efekt.** Commity tej techniki nie podają pomiarów. Tytuł PR #30, który dodał kernel NEON do tej ścieżki (T2), to „13tok/s on 3b q8_0 llama now”; PR #152 mówi o swojej zmianie „this pr did not affect the performance on my local laptop”. Interpretacja: zysk to zamiana konwersji int8 → f32 każdej wagi na iloczyn int8 × int8 w rejestrach SIMD; kwantyzacja aktywacji kosztuje O(b·k) i rozkłada się na m wierszy wag.

**Koszty i ograniczenia.**
- Aktywacje dostają 8-bitową siatkę na blok 32 ze skalą f16; to błąd, którego nie ma mnożenie w f32.
- W HEAD `quantize_f32_q8_0` zamienia wartości przez `v.cast()` do `i32x4`, czyli obcina w stronę zera. Pierwsza wersja ([`bbc782e820c9`](https://github.com/crabml/crabml/commit/bbc782e820c930437c573f4fcec160cb08604667)) miała `.round()`. llama.cpp b12110 w `quantize_row_q8_0` dla ARM używa `vcvtnq_s32_f32`, czyli zaokrąglenia do najbliższej. Interpretacja: błąd kwantyzacji aktywacji to do 1 LSB zamiast 0,5 LSB, systematycznie ściągany do zera. To samo dotyczy Q8_1.
- Interpretacja: każde `matmul_vec` kwantyzuje aktywacje od nowa i jednowątkowo, więc to samo `x` jest kwantyzowane trzy razy dla Q, K i V oraz dwa razy dla gate i up w FFN.
- Reguła par jest sprawdzana dopiero w runtime: zła para kończy się `unreachable!()` (issue #48: „internal error: entered unreachable code … I debug it and find `self` and `b` are both `Q4_1`”).

**Jak przenieść do innych silników.** Wymaga kerneli iloczynu dla par (format wag, format aktywacji) i bufora na skwantyzowane aktywacje. Kroki: (1) dla każdego formatu wag zdefiniować format aktywacji (8 bitów, ten sam rozmiar bloku, dodatkowe sumy, jeśli wagi mają minimum); (2) kwantyzować aktywacje raz na macierz, przed podziałem na wątki, z zaokrągleniem do najbliższej; (3) liczyć iloczyn blokowo w int32 i skalować raz na blok; (4) jedną kwantyzację współdzielić między macierzami czytającymi to samo wejście (Q, K, V). Pasuje do każdego silnika CPU z wagami 4–8-bitowymi; to już standard w ggml.

**Przydatność dla unpolar.** Brak. llama.cpp b12110 robi to samo w `ggml_compute_forward_mul_mat` (kwantyzacja `src1` do `vec_dot_type` raz na operację, dla wag Q8_0 to Q8_0) i zaokrągla poprawnie. Wariant crabml z obcięciem byłby dla budżetu 0,01 krokiem wstecz.

### T2. Kernele NEON z SDOT dla bloków Q8_0 i Q4

![T2: Kernele NEON z SDOT dla bloków Q8_0 i Q4](crabml--crabml/t2.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`8ce631861815`](https://github.com/crabml/crabml/commit/8ce631861815e5b0bbf448016508eab7da162f60) pierwszy GEMV na `std::simd` („3b q8_0 3.3t/s”), [`d100fde25e10`](https://github.com/crabml/crabml/commit/d100fde25e1031d71e76fe7738253f44048c02a2) kernel NEON Q8_0 × Q8_0 z `vdotq_s32`, [`bee56097b625`](https://github.com/crabml/crabml/commit/bee56097b6256d532ddef016aa22610b67ccf3be) wektorowa kwantyzacja NEON, „13tok/s on 3b q8_0 llama now”, [`62ea10baf23a`](https://github.com/crabml/crabml/commit/62ea10baf23a81d0771077977e066860ab2bf4fb) Q4_0 × Q8_0, [`baada0bdbb3a`](https://github.com/crabml/crabml/commit/baada0bdbb3a283fbff0d3a841f62948460c937b) Q4_1 × Q8_1, [`0151f893c2ef`](https://github.com/crabml/crabml/commit/0151f893c2ef86192bfb24fc7823779391bf0ea3) Q8_K × Q8_K, [`db55e53884a4`](https://github.com/crabml/crabml/commit/db55e53884a4740e0cd68e208c0ec4b3892bc97b) Q5_0 i Q5_1 (błędne) |
| PR | [#7](https://github.com/crabml/crabml/pull/7), [#29](https://github.com/crabml/crabml/pull/29), [#30](https://github.com/crabml/crabml/pull/30), [#164](https://github.com/crabml/crabml/pull/164), [#165](https://github.com/crabml/crabml/pull/165), [#213](https://github.com/crabml/crabml/pull/213), [#215](https://github.com/crabml/crabml/pull/215) |
| unpolar | **brak**: `ggml_vec_dot_q8_0_q8_0` w llama.cpp b12110 ma ten sam wzorzec, a dodatkowo ścieżkę i8mm i `tinyBLAS_Q0_ARM` |

**Problem.** Po T1 iloczyn blokowy to 32 mnożenia int8 i suma w int32. Pętla skalarna albo `std::simd` z konwersją do f32 nie wykorzystuje instrukcji iloczynu skalarnego int8, które ma ARMv8.2.

**Mechanizm.**
- [`d100fde25e10`](https://github.com/crabml/crabml/commit/d100fde25e1031d71e76fe7738253f44048c02a2) (PR [#29](https://github.com/crabml/crabml/pull/29), „optimize: q8_0 dot vec”), w HEAD `vec_dot_q8_0_q8_0_neon` w `cpu/buf/buf_q8_0.rs`:
  - pętla bierze dwa bloki naraz; każdy blok 32 bajtów ładują dwa `vld1q_s8`;
  - `vdotq_s32(zero, a, b)` (instrukcja SDOT) mnoży 16 par int8 i sumuje je po cztery do czterech lane'ów int32; dwie połówki bloku łączy `vaddq_s32`;
  - `vcvtq_f32_s32` i `vmlaq_n_f32(sumv, ·, d_a·d_b)` skalują blok; skale f16 konwertuje `f16::to_f32`;
  - dwa niezależne akumulatory `sumv0` i `sumv1` dla bloków `i` i `i+1`, na końcu `vaddvq_f32`; ostatni nieparzysty blok liczony osobno.
- [`bee56097b625`](https://github.com/crabml/crabml/commit/bee56097b6256d532ddef016aa22610b67ccf3be) (PR [#30](https://github.com/crabml/crabml/pull/30)) dodaje wektorową kwantyzację aktywacji NEON i `vec_dot` z przesunięciami, więc GEMV nie kopiuje wierszy.
- Kolejne formaty: Q4_0 ([`62ea10baf23a`](https://github.com/crabml/crabml/commit/62ea10baf23a81d0771077977e066860ab2bf4fb)) ładuje 16 bajtów nibbli przez `vld1q_u8`, rozdziela je `vandq_u8(·, 0x0F)` i `vshrq_n_u8(·, 4)`, odejmuje 8 i dalej liczy jak Q8_0; Q4_1 ([`baada0bdbb3a`](https://github.com/crabml/crabml/commit/baada0bdbb3a283fbff0d3a841f62948460c937b)) dolicza `m·s` skalarnie; Q8_K ([`0151f893c2ef`](https://github.com/crabml/crabml/commit/0151f893c2ef86192bfb24fc7823779391bf0ea3)) liczy superblok 256 w int32. Komentarz w [`0151f893c2ef`](https://github.com/crabml/crabml/commit/0151f893c2ef86192bfb24fc7823779391bf0ea3) o pomocniku `vdotq_s32`: „calling this is much slower than using the intrinsics”.
- Gate: `#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]`; README każe budować z `RUSTFLAGS="-C target-feature=+neon"`.

**Efekt.** Pomiary z PR-ów dla modelu 3B Q8_0, bez sprzętu i liczby wątków (interpretacja: autor pracował na Apple Silicon, na co wskazuje README „ARM (including Apple Silicon)”):
- PR #7 (2023-10-09): „3b q8_0 3.3t/s”;
- PR #30 (2024-02-17): „13tok/s on 3b q8_0 llama now”; domyślna liczba wątków w CLI z tego commita to 2;
- PR #103 (2024-03-12): „while inference a openllama3b-q8_0 at > 15tok/s”.
Interpretacja: między PR #7 a #30 zmieniła się też kwantyzacja aktywacji (T1) i wątki, więc to nie jest pomiar samego SDOT. Issue #110 (2024-03, M1, `open-llama-3b-q8_0.gguf`, 2 wątki) porównuje crabml „15.000993 tokens/s” z llama.cpp „15.80 tokens per second”.

**Koszty i ograniczenia.**
- `vdotq_s32` wymaga rozszerzenia `dotprod` (ARMv8.2); gate `target_feature = "neon"` tego nie sprawdza (interpretacja z kodu).
- Kernele Q5_0 i Q5_1 z [`db55e53884a4`](https://github.com/crabml/crabml/commit/db55e53884a4740e0cd68e208c0ec4b3892bc97b) mają ten sam układ kodu co wersja AVX2, która w tej analizie dała inny wynik niż fallback (T10); interpretacja z czytania: brak maskowania nibbli, jeden bajt `qh` rozgłoszony na wszystkie lane'y. Formaty Q2_K … Q6_K nie mają kernela NEON.
- Ogon pętli dla nieparzystej liczby bloków był miejscem błędu: [`6959a8acaf53`](https://github.com/crabml/crabml/commit/6959a8acaf533a2097f4ace1332a4d234c91634f) dodawał akumulator dwa razy, naprawił to [`57b0fd1eb1d3`](https://github.com/crabml/crabml/commit/57b0fd1eb1d3be7d26b285d1f2c1769b355bd72e).

**Jak przenieść do innych silników.** Dla każdego silnika CPU na ARM z wagami 4–8-bitowymi: blok 32 bajtów jako dwa rejestry 16-bajtowe, SDOT do int32, skala raz na blok, dwa akumulatory dla ILP (instruction-level parallelism, czyli równoległość instrukcji w rdzeniu). Na nowszych rdzeniach z i8mm warto liczyć dwa wiersze naraz przez `vmmlaq_s32`, jak llama.cpp.

**Przydatność dla unpolar.** Brak. llama.cpp b12110 (`ggml/src/ggml-cpu/arch/arm/quants.c`) ma w `ggml_vec_dot_q8_0_q8_0` ten sam wzorzec z `ggml_vdotq_s32`, a przy `__ARM_FEATURE_MATMUL_INT8` dodatkowo ścieżkę `vmmlaq_s32` dla dwóch wierszy; prefill Q8_0 na ARM z `dotprod` może iść przez `tinyBLAS_Q0_ARM` (`llamafile/sgemm.cpp`). Kernel crabml jest podzbiorem tego, czego unpolar już używa.

### T3. Wagi bez kopiowania z pliku mmap

![T3: Wagi bez kopiowania z pliku mmap](crabml--crabml/t3.svg)

| | |
| --- | --- |
| Kategoria | `loading-startup` |
| Commity | [`086626114ec2`](https://github.com/crabml/crabml/commit/086626114ec276e718d2335b45a8afb797966c88) loader GGUF przez `memmap2`, [`504870fe99a4`](https://github.com/crabml/crabml/commit/504870fe99a4f5f4f7506179112895192ff3f79e) bloki Q8_0 jako wycinek mapowania, [`602edb368bd9`](https://github.com/crabml/crabml/commit/602edb368bd945e5ab3a6f38d938f1a659f5b4df) embedding zostaje skwantyzowany, [`b2e7cd131c6b`](https://github.com/crabml/crabml/commit/b2e7cd131c6b5c7245048af65e21d88406b5cfa7) `madvise(WillNeed)`, [`901f380db4ab`](https://github.com/crabml/crabml/commit/901f380db4abbcea416407bf962d27805b49c256) opcja `--mlock` (domyślnie włączona), [`62ea10baf23a`](https://github.com/crabml/crabml/commit/62ea10baf23a81d0771077977e066860ab2bf4fb) `mlock` domyślnie wyłączony |
| PR | [#6](https://github.com/crabml/crabml/pull/6), [#57](https://github.com/crabml/crabml/pull/57), [#85](https://github.com/crabml/crabml/pull/85), [#155](https://github.com/crabml/crabml/pull/155), [#164](https://github.com/crabml/crabml/pull/164) |
| unpolar | **brak**: unpolar już ładuje wagi przez `mmap` (`load_mode = MMAP`) |

**Problem.** Kopiowanie wag do RAM kosztuje czas startu i pamięć równą rozmiarowi modelu. README stawia cel „`mmap()` from day one, minimized memory requirement with various quantization support”.

**Mechanizm.**
- [`086626114ec2`](https://github.com/crabml/crabml/commit/086626114ec276e718d2335b45a8afb797966c88) (2023-09-16): `GGUFFileLoader` mapuje plik przez `Mmap::map`; `GGUFFile<'a>` i `GGUFTensorInfo<'a>` trzymają wycinki `&'a [u8]` zmapowanego pliku.
- Bufory wag rzutują te bajty na tablice bloków: `QuantBufQ8_0::from_bytes` robi `slice::from_raw_parts(ptr as *const BlockQ8_0, len)` i owija wynik w `Cow::Borrowed`. Struktury bloków (`#[repr(C, packed)]`, np. `BlockQ8_0 { d: f16, qs: [i8; 32] }`) są bajt w bajt zgodne z GGUF.
- Lifetime `'a` przechodzi przez `CpuTensor<'a>` i `CpuLlamaModel<'a>`, więc kompilator pilnuje, żeby tensor wag nie przeżył mapowania.
- Do f32 kopiowane są tylko wagi normalizacji (`dequantize(GGMLType::F32)` w `model.rs`). Od [`602edb368bd9`](https://github.com/crabml/crabml/commit/602edb368bd945e5ab3a6f38d938f1a659f5b4df) embedding zostaje skwantyzowany, a `copy_rows_from` dekwantyzuje tylko wiersze tokenów.
- [`b2e7cd131c6b`](https://github.com/crabml/crabml/commit/b2e7cd131c6b5c7245048af65e21d88406b5cfa7) dodaje `mmap.advise(WillNeed)`, żeby jądro czytało plik z wyprzedzeniem. [`901f380db4ab`](https://github.com/crabml/crabml/commit/901f380db4abbcea416407bf962d27805b49c256) dodaje `--mlock` („mlock the mmaped file, it can help run faster without swapping”) z wartością domyślną `true`, a dwa dni później [`62ea10baf23a`](https://github.com/crabml/crabml/commit/62ea10baf23a81d0771077977e066860ab2bf4fb) zmienia ją na `false` (komentarz w CLI: „it may takes a while to open the file if mlock is enabled”).
- W HEAD: `GGUFFileLoader::new(path, mlock)` w `crabml-core/src/gguf.rs`, `from_bytes` w `cpu/buf/buf_*.rs`, `load_tensor` w `crabml-llama2/src/model.rs`.

**Efekt.** Commity i PR nie podają pomiarów czasu ładowania ani pamięci.

**Koszty i ograniczenia.**
- `from_raw_parts` zakłada wyrównanie danych tensora w pliku; jawnego sprawdzenia nie ma (interpretacja z kodu).
- Ścieżka GPU kopiuje wagi do własnych buforów i wymaga f32 (T14).
- `mlock` na modelu wielkości RAM może trwać długo albo się nie udać; stąd prawdopodobnie zmiana wartości domyślnej (interpretacja).

**Jak przenieść do innych silników.** Wymaga formatu pliku, w którym układ bloków na dysku jest układem w pamięci, i języka, który pozwala bezpiecznie pożyczyć wycinek mapowania. Kroki: mapować plik, rzutować wycinki na struktury bloków bez kopii, dekwantyzować przy ładowaniu tylko małe tensory, a embedding czytać wierszami. Pasuje do lokalnych silników CPU; ggml robi to od dawna.

**Przydatność dla unpolar.** Brak. unpolar ładuje model przez `mmap` (`load_mode = MMAP`) i nie robi repackingu (`use_extra_bufts = false`); w budżecie iOS zmapowane wagi to 1,0 MB (D29).

### T4. Pula wątków ze spin-wait i podział GEMV na kafle po 16 wierszy

![T4: Pula wątków ze spin-wait i podział GEMV na kafle po 16 wierszy](crabml--crabml/t4.svg)

| | |
| --- | --- |
| Kategoria | `cpu-overhead` |
| Commity | [`98bbea512d0d`](https://github.com/crabml/crabml/commit/98bbea512d0d131c526a65e326522a08537e751d) benchmark: rayon wolniejszy od pętli, [`bee56097b625`](https://github.com/crabml/crabml/commit/bee56097b6256d532ddef016aa22610b67ccf3be) zadania po 4 wiersze, [`b91da6c44d5a`](https://github.com/crabml/crabml/commit/b91da6c44d5aa82b9abd4420b2f43618757ca41e) rozdzielenie `matmul_vec` i `batch_matmul`, [`1752007e4fe6`](https://github.com/crabml/crabml/commit/1752007e4fe662f8eb1f62765df61d5a2a87b270) kafel 16, [`1cd4f227f5cb`](https://github.com/crabml/crabml/commit/1cd4f227f5cb1cf460b6901f5a6590e17029fe88) własna pula z czekaniem aktywnym |
| PR | [#2](https://github.com/crabml/crabml/pull/2), [#30](https://github.com/crabml/crabml/pull/30), [#138](https://github.com/crabml/crabml/pull/138), [#145](https://github.com/crabml/crabml/pull/145), [#146](https://github.com/crabml/crabml/pull/146) |
| unpolar | **brak**: pula ggml ma spin-barierę z `cpu_relax` i dynamiczny podział kafli przez `current_chunk` |

**Problem.** Generowanie tokena to ponad sto wywołań GEMV, a każde wymaga rozesłania pracy i poczekania na wątki. Przy małych macierzach koszt koordynacji jest porównywalny z obliczeniem.

**Mechanizm.**
- [`98bbea512d0d`](https://github.com/crabml/crabml/commit/98bbea512d0d131c526a65e326522a08537e751d) (PR [#2](https://github.com/crabml/crabml/pull/2)) dodaje rayon i benchmark w `crabml-core/benches/matmul.rs` (macierz 100 × 500): „benchmark_par_simple_matmul … 40,225 ns/iter” wobec „benchmark_simple_matmul … 35,747 ns/iter”, czyli wersja równoległa była wolniejsza.
- Ziarno pracy rosło: zadanie na wiersz, potem na 8 i 4 wiersze ([`bee56097b625`](https://github.com/crabml/crabml/commit/bee56097b6256d532ddef016aa22610b67ccf3be)), potem na 16 ([`1752007e4fe6`](https://github.com/crabml/crabml/commit/1752007e4fe662f8eb1f62765df61d5a2a87b270): „it seems that using 16 as tile is a bit faster than the original 4”).
- [`1cd4f227f5cb`](https://github.com/crabml/crabml/commit/1cd4f227f5cb1cf460b6901f5a6590e17029fe88) („optimize: use a vanilla thread pool”, PR [#146](https://github.com/crabml/crabml/pull/146)) usuwa rayon i dodaje `ThreadPool` (`cpu/thread_pool.rs`):
  - n wątków OS, każdy z własnym kanałem `crossbeam_channel`; w pętli `recv()`, wykonanie zadania, `counter.fetch_sub(1)`;
  - `scoped(f)` zbiera zadania, pierwsze wykonuje wątek wołający, pozostałe idą round-robin do kanałów;
  - czekanie to pętla aktywna `while counter.load(Relaxed) > 1 {}`.
- `gemv_dense_2d_2d` dzieli wynik na `thread_num` ciągłych części (`work_len = len / thread_num`), a każda część jest liczona kaflami `chunk_len = 16` kolejnych wyjść.

**Efekt.** Komentarz w kodzie z [`1cd4f227f5cb`](https://github.com/crabml/crabml/commit/1cd4f227f5cb1cf460b6901f5a6590e17029fe88): „a busy loop here appears to be faster than using crossbeam's WaitGroup. generating a token can trigger 100+ task coordination operations (using condvar inside), which might introduce an overhead about 2ms for each token generation.” PR #146: „~the performance on matmul improved on 1 thread but degrated on 2 threads, while it also utilized the current thread to compute. 🤔~ after replaced crossbeam's waitgroup with a busy loop, it seems worked.” Liczb przed i po nie ma.

**Koszty i ograniczenia.**
- Czekanie aktywne zajmuje rdzeń wołającego; na urządzeniu mobilnym to energia (interpretacja).
- Podział statyczny: najwolniejszy rdzeń (np. rdzeń efektywnościowy) wydłuża całe wywołanie.
- Pula obsługuje tylko GEMV; attention, softmax, RoPE i RMSNorm liczą się w HEAD na jednym wątku (PR #146 zostawia niezaznaczone „use thread pool in attentions (maybe in another PR)”).
- `spawn` wydłuża lifetime zadania przez `mem::transmute` do `'static`; poprawność zależy od tego, że `scoped` zawsze czeka na koniec.

**Jak przenieść do innych silników.** Dla silników CPU z wieloma małymi operacjami na token: wątki tworzyć raz, rozsyłać pracę bez alokacji, wątek wołający niech liczy część pracy, a czekanie niech będzie krótką pętlą aktywną z instrukcją `yield`/`pause`. Lepszy od podziału statycznego jest licznik atomowy, z którego wątki pobierają kolejne kafle; to ma ggml.

**Przydatność dla unpolar.** Brak. ggml w llama.cpp b12110 ma to wszystko w lepszej postaci: `ggml_barrier` kręci się na liczniku z `ggml_thread_cpu_relax`, a `mul_mat` przydziela kafle (16 albo 64 wiersze) dynamicznie przez `atomic_fetch_add` na `current_chunk` (`ggml/src/ggml-cpu/ggml-cpu.c`).

### T5. KV cache prealokowany bez zerowania pamięci

![T5: KV cache prealokowany bez zerowania pamięci](crabml--crabml/t5.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`347327056176`](https://github.com/crabml/crabml/commit/3473270561762a6669d25e769ce7cd724cbf651d) bufor head-major na cały `seq_len`, `resize(1, 0)` i `concatenate`, [`bed263a1c09b`](https://github.com/crabml/crabml/commit/bed263a1c09b495bca17334aaa2f3540f610233a) alokacja bufora f16 bez zapisu zer, [`f2ed42861480`](https://github.com/crabml/crabml/commit/f2ed4286148041c9f9bac233758770fdf9cf061b) `with_capacity` i `set_len` zamiast `Vec<u16>` |
| PR | [#121](https://github.com/crabml/crabml/pull/121), [#126](https://github.com/crabml/crabml/pull/126), [#133](https://github.com/crabml/crabml/pull/133) |
| unpolar | **częściowa**: llama.cpp b12110 zeruje cały bufor KV `memset`em po `vm_allocate`, więc 12,6 MB KV liczy się do `phys_footprint` od startu; bez zerowania strony dochodziłyby z użyciem |

**Problem.** KV cache rezerwowany na cały kontekst zajmuje pamięć proporcjonalną do `seq_len`, choć większość promptów używa tylko części. Do tego wypełnianie bufora zerami trwa: PR #126 podaje „84ms~200ms” na przygotowanie KV cache (bez sprzętu i modelu).

**Mechanizm.**
- [`347327056176`](https://github.com/crabml/crabml/commit/3473270561762a6669d25e769ce7cd724cbf651d) („make a better kv cache layout”, PR [#121](https://github.com/crabml/crabml/pull/121)): `Llama2Runner::new` alokuje dla każdej warstwy `T::alloc(&[n_kv_heads, seq_len, head_dim])` i od razu `.resize(1, 0)`. Kształt ma 0 tokenów, ale `strides` i bufor zostają z pełnej rezerwacji („the underlying storage & strides is not changed during resize”). Nowy token dopisuje `concatenate(axis = 1)` w zarezerwowane miejsce, bez realokacji i przesuwania danych.
- Alokacja przed [`bed263a1c09b`](https://github.com/crabml/crabml/commit/bed263a1c09b495bca17334aaa2f3540f610233a) to `vec![f16::ZERO; buf_size]`, czyli zapis każdego elementu. PR #126: „it seems that allocating `Vec<f16>` for kv cache is very slow (84ms~200ms), as it seems that it need some memset, as f16::ZERO is actually not a zero value. this PR initialize a zero valued `Vec<u16>` instead, then reinterpret it to a `Vec<f16>`.”
- [`f2ed42861480`](https://github.com/crabml/crabml/commit/f2ed4286148041c9f9bac233758770fdf9cf061b) (PR [#133](https://github.com/crabml/crabml/pull/133)): „Simplify dirty f16 buffer allocation. Fix the double-sized buffer bug. (For there is no type hint when creating a u16 vec, the buffer will be created as i32 vec by default.)”. W HEAD `alloc_f16_buf` w `cpu/buf/buf_f16.rs` to `Vec::with_capacity(len)` i `set_len(len)`: pamięć bez żadnego zapisu.
- Interpretacja przyczyny: bity `f16::ZERO` to 0x0000, więc uzasadnienie z PR jest nieścisłe. Rust używa `alloc_zeroed` (calloc, leniwie zerowane strony) tylko dla typów, które std rozpoznaje jako zero (`IsZero`); `half::f16` do nich nie należy, więc `vec![f16::ZERO; n]` zapisywało każdy element i dotykało każdej strony.
- Interpretacja skutku: przy dużym buforze alokator bierze strony z systemu leniwie, więc do RSS (pamięci rezydentnej) wchodzą tylko strony z zapisanymi tokenami. W układzie head-major każda głowa KV ma osobny ciągły obszar, więc zapis kolejnych tokenów dotyka kolejnych stron każdej głowy.

**Efekt.** Jedyna liczba to czas alokacji z PR #126 („84ms~200ms”, sprzęt i model nie podane). Commity nie mierzą pamięci rezydentnej.

**Koszty i ograniczenia.**
- `set_len` na niezainicjalizowanej pamięci jest poprawne tylko dlatego, że attention czyta najwyżej `kv_cache_len()` zapisanych tokenów; odczyt poza nimi byłby niezdefiniowanym zachowaniem.
- [`bed263a1c09b`](https://github.com/crabml/crabml/commit/bed263a1c09b495bca17334aaa2f3540f610233a) miał błąd: `vec![0; len]` bez typu to `Vec<i32>`, więc bufor był dwa razy większy, a `from_raw_parts` deklarował zły układ przy zwalnianiu; naprawił to [`f2ed42861480`](https://github.com/crabml/crabml/commit/f2ed4286148041c9f9bac233758770fdf9cf061b).
- `concatenate` nie sprawdza, czy zapis mieści się w `seq_len`; w układzie head-major przepełnienie nadpisałoby po cichu obszar sąsiedniej głowy (interpretacja z kodu, PR #150 zostawia niezaznaczone „check context length on prefilling”).

**Jak przenieść do innych silników.** Wymaga bufora stanu, który jest czytany tylko w zakresie zapisanych pozycji, i alokatora, który oddaje świeże strony z systemu. Kroki: (1) rezerwować bufor na maksymalny kontekst; (2) nie wypełniać go zerami, jeśli pamięć pochodzi prosto z systemu (`mmap` anonimowy, `vm_allocate`, `calloc` dużych bloków) i już jest zerowa; (3) zapisywać tokeny w kolejnych stronach; (4) mierzyć pamięć fizyczną, nie zarezerwowaną. Największy zysk mają silniki mobilne i przeglądarkowe, w których limitem jest pamięć fizyczna procesu.

**Przydatność dla unpolar.** Częściowa.
- Fakt (llama.cpp b12110): bufor KV powstaje w `llama_memory_bufs::emplace` ([src/llama-memory.cpp](https://github.com/ggml-org/llama.cpp/blob/b12110/src/llama-memory.cpp)), który zaraz po alokacji woła `ggml_backend_buffer_clear(buf.get(), 0)` z komentarzem „initialize the buffer to avoid NaNs in the padding”. Bufor CPU pochodzi z `ggml_aligned_malloc`, który na Apple używa `vm_allocate` ([ggml/src/ggml.c](https://github.com/ggml-org/llama.cpp/blob/b12110/ggml/src/ggml.c)), czyli dostaje strony zerowane leniwie przez jądro. `memset` zapisuje zera w każdej stronie, więc cały KV cache staje się pamięcią brudną. Ten sam `emplace` tworzy bufor stanu rekurencyjnego.
- Fakt (profil unpolar): KV cache to 12,6 MB budżetu iOS (6 warstw attention, `n_ctx` 1 024), szczyt na iPhonie to 118,93 MB przy `n_ubatch` 64, czyli 11,1 MB marginesu do 130 MB; przypadek iPada przy `n_ctx` 2 048 to 138,94 MB.
- Interpretacja: bez `memset` do `phys_footprint` weszłyby tylko strony z zapisanymi komórkami KV. Typowy prompt to 37 tokenów szablonu i nagłówka, tekst elementu i 38–80 tokenów pytania, więc przy krótkich elementach dotknięta byłaby mała część bufora. Szczyt liczy jednak najdłuższy prompt w procesie: przy 957 tokenach i `n_ctx` 1 024 zysk znika. Realna wartość to pamięć płacona za użyte tokeny, a nie za `n_ctx`, co ułatwia dłuższe okno (np. `n_ctx` 2 048 na iPadzie) bez kosztu dla krótkich elementów.
- Interpretacja: bez flash attention llama.cpp trzyma V transponowane (`v_trans`), więc zapis jednej komórki dotyka wszystkich stron V; zysk dotyczyłby wtedy tylko połowy K. Stan rekurencyjny (40,4 MB) jest zapisywany w całości przy każdym elemencie, więc tam zysku nie ma.
- Reguły: zmiana nie dotyka wag, mapowania ani repackingu, a odczyty są identyczne bitowo, bo strony z `vm_allocate` też są zerowe. Wymaga małej łatki w llama.cpp i przeniesienia jej przy zmianie wersji.
- Następny krok: w `llama_memory_bufs::emplace` pominąć `ggml_backend_buffer_clear`, gdy bufor jest świeżym buforem CPU na Apple; sprawdzić, czy `BasalRuntime` nie woła `llama_memory_clear(mem, true)` między elementami (to znowu zapisze zera). Zmierzyć na iPhonie Air: trzy świeże procesy, szczyt `phys_footprint` dla zestawu typowych elementów i dla najdłuższego promptu, przy `n_ctx` 1 024 i 2 048, ms na element i zgodność odczytów (oczekiwana identyczność).

### T6. KV cache w f16 z konwersją przy zapisie

![T6: KV cache w f16 z konwersją przy zapisie](crabml--crabml/t6.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`db54456b5fe4`](https://github.com/crabml/crabml/commit/db54456b5fe41230af1b7188ab477a0851be3766) bufor f16 (warunek), [`79bedbf8f6eb`](https://github.com/crabml/crabml/commit/79bedbf8f6eb7f49d42523f4aa2c17c38026efa3) KV cache w f16, [`478832d2cdae`](https://github.com/crabml/crabml/commit/478832d2cdaed8b02ea053f5e235af8d23ec2abe) konwersja w locie przy `concatenate`, [`698a9f348968`](https://github.com/crabml/crabml/commit/698a9f3489683e00d6b4365fdb626d1e1ec96345) konwersja NEON `fcvtn` |
| PR | [#87](https://github.com/crabml/crabml/pull/87), [#88](https://github.com/crabml/crabml/pull/88), [#122](https://github.com/crabml/crabml/pull/122), [#143](https://github.com/crabml/crabml/pull/143) |
| unpolar | **brak**: f16 to domyślny typ KV w llama.cpp |

**Problem.** KV cache w f32 zajmuje 4 bajty na liczbę i tyle samo przepustowości pamięci przy każdym kroku attention.

**Mechanizm.**
- [`db54456b5fe4`](https://github.com/crabml/crabml/commit/db54456b5fe41230af1b7188ab477a0851be3766) (PR [#87](https://github.com/crabml/crabml/pull/87)) dodaje wariant `CpuTensorBuf::F16`, a [`79bedbf8f6eb`](https://github.com/crabml/crabml/commit/79bedbf8f6eb7f49d42523f4aa2c17c38026efa3) (PR [#88](https://github.com/crabml/crabml/pull/88)) parametr `use_f16_kv_cache` w `Llama2Runner::new`. CLI w HEAD uruchamia runner CPU zawsze z f16, a wgpu z f32.
- Zapis: K i V wychodzą z projekcji jako f32. Od [`478832d2cdae`](https://github.com/crabml/crabml/commit/478832d2cdaed8b02ea053f5e235af8d23ec2abe) (PR [#122](https://github.com/crabml/crabml/pull/122)) `concatenate` konwertuje je w locie przy kopiowaniu, zamiast budować tymczasowy `Vec<f16>`. [`698a9f348968`](https://github.com/crabml/crabml/commit/698a9f3489683e00d6b4365fdb626d1e1ec96345) (PR [#143](https://github.com/crabml/crabml/pull/143)) dodaje `vec_convert_f16_f32_neon`: po cztery liczby `vld1q_f32`, `fcvtn` (wstawka asm) i `vst1_u16`; poza ARM to pętla skalarna.
- Odczyt: attention konwertuje Q (albo prawdopodobieństwa P) do f16 przy każdym wywołaniu (`quantize_f32_f16`, nowy `Vec`) i liczy iloczyn f16 × f16 (T7).
- Historia #88 pokazuje kłopoty z poprawnością: „f16 kv cache seems works, but the result looks not good”, potem „fix kv cache”.

**Efekt.** Commity i PR nie podają pomiarów szybkości ani pamięci. Interpretacja z rozmiaru typu: pamięć KV na token spada o połowę.

**Koszty i ograniczenia.**
- Konwersja przy zapisie i przy każdym odczycie oraz alokacja tymczasowego bufora Q/P w każdym wywołaniu.
- PR #122: „made a specialized unrolled concatenate impl but looks not works, maybe remove it later”.
- Na x86 nie ma ścieżki SIMD f16, więc tam f16 to tylko oszczędność pamięci (interpretacja z kodu).

**Jak przenieść do innych silników.** Standard: KV w f16 (albo bf16), konwersja przy zapisie, iloczyn w f16 z akumulacją w f32. Na ARM konwersja to jedna instrukcja `fcvtn` na cztery liczby.

**Przydatność dla unpolar.** Brak. llama.cpp domyślnie trzyma KV w f16 i unpolar to ma; 12,6 MB w budżecie iOS to już rozmiar w f16.

### T7. Attention na f16 KV: iloczyn skalarny dla Q i K, FMA dla P i V

![T7: Attention na f16 KV: iloczyn skalarny dla Q i K, FMA dla P i V](crabml--crabml/t7.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`bee56097b625`](https://github.com/crabml/crabml/commit/bee56097b6256d532ddef016aa22610b67ccf3be) iloczyn NEON dla strided A, [`322bb684aefe`](https://github.com/crabml/crabml/commit/322bb684aefec6243a739c14b3af16a362995d7c) ścieżka FMA (axpy) dla dostępu kolumnowego, [`e6e3c196fd42`](https://github.com/crabml/crabml/commit/e6e3c196fd422574816869a6ee077e38841c4b42) `batch_matmul` z wyborem ścieżki po stride, [`698a9f348968`](https://github.com/crabml/crabml/commit/698a9f3489683e00d6b4365fdb626d1e1ec96345) attention jednowątkowe |
| PR | [#30](https://github.com/crabml/crabml/pull/30), [#124](https://github.com/crabml/crabml/pull/124), [#142](https://github.com/crabml/crabml/pull/142), [#143](https://github.com/crabml/crabml/pull/143) |
| unpolar | **brak**: attention w llama.cpp liczy ggml własnymi kernelami; nie ma tu czego przenosić |

**Problem.** Attention ma dwa iloczyny z KV cache: wyniki `Q·Kᵀ` (wiersz K razy q) i wyjście `P·V` (suma wierszy V ważona prawdopodobieństwami). Przy cache w układzie „wiersz = token” drugi iloczyn liczony jako iloczyn skalarny czyta kolumny V, czyli pamięć z krokiem `head_dim`.

**Mechanizm.**
- PR #124 ([`322bb684aefe`](https://github.com/crabml/crabml/commit/322bb684aefec6243a739c14b3af16a362995d7c)): „When calculating attentions, we encounter two shapes: 1. dot_product(matrix row, vector) 2. dot_product(matrix column, vector). The first is inherently cache-friendly. the second is not; however, we can consider the matmul as a interations of fused multiply-add operations. `for mi in 0..m { c[mi] += a[a_offset + mi] * b; }`”.
- W HEAD `batch_matmul_simd_f16` w `cpu/primitives/batch_matmul.rs` wybiera ścieżkę po stride B:
  - `stride_bk == 1` (Q·Kᵀ): `vec_dot_f16_f16_simd`, 16 elementów na iterację, dwa akumulatory `float16x8` (`vfmaq_f16`), redukcja do f32 na końcu;
  - `stride_bn == 1` (P·V): dla każdego tokena `s` `vec_fma_f16_f16_neon` dodaje `p[s]·V[s, :]` do akumulatora `tmpc: Vec<f16>`, potem konwersja do f32.
- [`e6e3c196fd42`](https://github.com/crabml/crabml/commit/e6e3c196fd422574816869a6ee077e38841c4b42) (PR [#142](https://github.com/crabml/crabml/pull/142)) pomija `transpose` i `contiguous` przy jednym tokenie, a `contiguous()` dla tensora już ciągłego jest no-opem.

**Efekt.** PR #124: „in my benchmarks, this FMA iterations performs exactly same as the DOTPRODUCT iterations”. Innych pomiarów nie ma.

**Koszty i ograniczenia.**
- Akumulacja w f16 (rejestry `float16x8`, `tmpc` w f16). Interpretacja: błąd rośnie z długością sumy, czyli z długością kontekstu w P·V.
- Attention liczy się na jednym wątku: [`698a9f348968`](https://github.com/crabml/crabml/commit/698a9f3489683e00d6b4365fdb626d1e1ec96345) ma krok „disalbe rayon yet”, a pula z T4 obsługuje tylko GEMV.
- Wcześniejsza wersja ścieżki FMA indeksowała głowy przez `%`, co było poprawne tylko przy `n_heads == n_kv_heads` (T8).

**Jak przenieść do innych silników.** Dla attention bez flash attention na CPU: Q·Kᵀ jako iloczyny skalarne po wierszach K, P·V jako axpy po wierszach V, oba po ciągłej pamięci. Akumulator warto trzymać w f32, a pracę dzielić między wątki po głowach.

**Przydatność dla unpolar.** Brak. W `qwen35` tylko 6 z 24 warstw ma attention, liczy je ggml (`mul_mat` albo `flash_attn_ext`), a kernele crabml nie przenoszą się do grafu ggml. Akumulacja f16 bez pomiaru dryfu nie pasuje do budżetu 0,01.

### T8. GQA i MQA bez powielania K i V

![T8: GQA i MQA bez powielania K i V](crabml--crabml/t8.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`54fa10e2f4e6`](https://github.com/crabml/crabml/commit/54fa10e2f4e6ea461fab555ed8cbfa3e6b5ae103) powtórzenie jako widok w striderze, [`61912865f4ed`](https://github.com/crabml/crabml/commit/61912865f4ed0e2656187a1f41ec048e09bcba7a) powielanie K i V przed zapisem (krok wstecz), [`3cfc534b58b2`](https://github.com/crabml/crabml/commit/3cfc534b58b25f2ae52da13bdf9a5d70e5b8dd3b) cache tylko z głowami KV i rozgłaszanie w kernelu, [`901f380db4ab`](https://github.com/crabml/crabml/commit/901f380db4abbcea416407bf962d27805b49c256) poprawne mapowanie głów (`/` zamiast `%`) |
| PR | [#3](https://github.com/crabml/crabml/pull/3), [#24](https://github.com/crabml/crabml/pull/24), [#103](https://github.com/crabml/crabml/pull/103), [#155](https://github.com/crabml/crabml/pull/155) |
| unpolar | **brak**: ggml obsługuje GQA przez rozgłaszanie wymiaru głów w `mul_mat` |

**Problem.** W GQA (grouped-query attention, kilka głów zapytań dzieli jedną głowę K i V) i MQA (jedna głowa KV dla wszystkich) prosty kod powiela K i V do liczby głów zapytań, co mnoży pamięć cache i ruch w attention przez `n_heads / n_kv_heads`.

**Mechanizm.**
- [`54fa10e2f4e6`](https://github.com/crabml/crabml/commit/54fa10e2f4e6ea461fab555ed8cbfa3e6b5ae103) (PR [#3](https://github.com/crabml/crabml/pull/3), 2023-10): `TensorStrider` dostał pole `repeats`, a `repeat_ref` zwracał widok bez kopii.
- [`61912865f4ed`](https://github.com/crabml/crabml/commit/61912865f4ed0e2656187a1f41ec048e09bcba7a) („remove repeats in attention”, PR [#24](https://github.com/crabml/crabml/pull/24), 2023-12-31) usunął widok i powielał K i V przez `repeat_n` przed zapisem; cache miał kształt `[seq, n_heads, head_size]`. Interpretacja: `repeat_n` kafelkował cały tensor, więc głowa `h` dostawała głowę KV `h % n_kv_heads`, a nie `h / group` jak w konwencji Llama.
- [`3cfc534b58b2`](https://github.com/crabml/crabml/commit/3cfc534b58b25f2ae52da13bdf9a5d70e5b8dd3b) („do not repeat tensor before adding to kv cache”, PR [#103](https://github.com/crabml/crabml/pull/103)) przywrócił cache `[seq, n_kv_heads, head_dim]`; kernel wybiera wiersz przez `(bi % a_batch)`.
- [`901f380db4ab`](https://github.com/crabml/crabml/commit/901f380db4abbcea416407bf962d27805b49c256) („feat: Support mistral”, PR [#155](https://github.com/crabml/crabml/pull/155), punkt „fix gqa”) w `batch_matmul_simd_f16` liczy `offset_b = (bi_a / batch_broadcast) * stride_bb`. Komentarz: „On Grouped Query Attention, the batch size of A is always a multiple of the batch size of B.”

**Efekt.** PR #103: „now we can inference gemma-2b-q8_0 at 18tok/s” z wydrukiem „18.82801 tokens/s, 2 threads” oraz „while inference a openllama3b-q8_0 at > 15tok/s”. Sprzęt nie podany, brak wartości sprzed zmiany. Interpretacja: Gemma-2B używa MQA, więc powielanie z #24 kosztowało tam najwięcej.

**Koszty i ograniczenia.**
- W HEAD ścieżka z KV w f32 (`batch_matmul_naive_f32`) nadal indeksuje przez `%`, więc dla GQA z `n_kv_heads > 1` mapowanie głów jest inne niż w Llama; CLI na CPU używa f16, więc domyślna ścieżka jest poprawna (interpretacja z kodu).
- Shader wgpu `batch_matmul.wgsl` w HEAD nie rozgłasza głów KV (interpretacja z kodu).
- Testy używały modeli MHA (tinyllamas), więc różnica `%` i `/` nie wychodziła.

**Jak przenieść do innych silników.** Cache tylko z głowami KV; w kernelu attention indeks głowy KV to `h / (n_heads / n_kv_heads)`. Test regresyjny powinien używać modelu GQA z `1 < n_kv_heads < n_heads`, bo dla MHA i MQA błędne mapowania dają ten sam wynik.

**Przydatność dla unpolar.** Brak. ggml rozgłasza wymiar głów w `mul_mat` i `flash_attn_ext`, więc llama.cpp nie powiela K i V; KV 12,6 MB w budżecie iOS to już rozmiar bez powielania.

### T9. Wymiar batch w prymitywach bez włączonego batched prefill

![T9: Wymiar batch w prymitywach bez włączonego batched prefill](crabml--crabml/t9.svg)

| | |
| --- | --- |
| Kategoria | `batching-scheduling` |
| Commity | [`1e622975d56c`](https://github.com/crabml/crabml/commit/1e622975d56c7d15dc1c627ee3cb884de0dce953) osobny `prefill` i `generate`, [`d70946a4877b`](https://github.com/crabml/crabml/commit/d70946a4877bdbc154f514df12eecb2fcc4bc22e) wymiar batch w prymitywach CPU, [`c52c2ba12a5c`](https://github.com/crabml/crabml/commit/c52c2ba12a5c5c24199883c1c975b624fb5c704b) wymiar batch w modelu, [`1752007e4fe6`](https://github.com/crabml/crabml/commit/1752007e4fe662f8eb1f62765df61d5a2a87b270) GEMV dla batcha i logity tylko z ostatniego wiersza, batch niewłączony |
| PR | [#131](https://github.com/crabml/crabml/pull/131), [#136](https://github.com/crabml/crabml/pull/136), [#139](https://github.com/crabml/crabml/pull/139), [#145](https://github.com/crabml/crabml/pull/145) |
| unpolar | **brak**: llama.cpp już liczy prefill w ubatchach z maską i logitami tylko dla żądanych pozycji |

**Problem.** Prefill liczony token po tokenie czyta wszystkie wagi raz na token i liczy logity całego słownika dla każdego tokena promptu. PR #131: „we found that the prefill phase may cost a lot of time (might because the cache is not hot?) this pr seperated the prefill and generation phases. in the future, the prefill could be optimized with batching.”

**Mechanizm.**
- [`1e622975d56c`](https://github.com/crabml/crabml/commit/1e622975d56c7d15dc1c627ee3cb884de0dce953) (PR [#131](https://github.com/crabml/crabml/pull/131)) wydziela `prefill` i `generate`; CLI wypisuje osobno czas promptu i tokens/s generacji.
- [`d70946a4877b`](https://github.com/crabml/crabml/commit/d70946a4877bdbc154f514df12eecb2fcc4bc22e) (PR [#136](https://github.com/crabml/crabml/pull/136)): wymiar batch w `rms_norm`, `softmax`, `rope` (pozycja `pos + bi`), `copy_rows_from` (embedding wielu tokenów), `concatenate`, `matmul` i `bmm`.
- [`c52c2ba12a5c`](https://github.com/crabml/crabml/commit/c52c2ba12a5c5c24199883c1c975b624fb5c704b) (PR [#139](https://github.com/crabml/crabml/pull/139)): `forward_llama(tokens: &[usize], pos)` z `x` o kształcie `[n_batch, embed_dim]`, attention jako 3D `batch_matmul`, zapis `n_batch` wierszy KV naraz.
- [`1752007e4fe6`](https://github.com/crabml/crabml/commit/1752007e4fe662f8eb1f62765df61d5a2a87b270) (PR [#145](https://github.com/crabml/crabml/pull/145)): `forward` kopiuje ostatni wiersz i tylko dla niego liczy logity; `prefill` dostaje parametr `_batched`, ale krok w commicie to „not enable batch yet”, a pętla zostaje: `for (pos, token) in prompt_tokens.iter().enumerate() { self.forward(&[*token], base_pos + pos)?; }`. Tak jest w HEAD.
- GEMV dla batcha (`gemv_dense_2d_2d`) liczy `vec_dot` dla każdej pary (token, wiersz wag), więc wiersz wag jest czytany osobno dla każdego tokena; nie ma kafli GEMM, które ładują wiersz raz dla wielu tokenów.

**Efekt.** Commity i PR nie podają pomiarów prefillu.

**Koszty i ograniczenia.**
- Interpretacja: w repozytorium nie ma maski przyczynowej (brak `mask` i `causal` w kodzie), a `softmax_inplace(2)` normalizuje cały wiersz. Przy `n_batch > 1` token `i` widziałby klucze tokenów `> i` z tego samego batcha, co tłumaczy, dlaczego batch został wyłączony.
- Interpretacja: przy prefillu token po tokenie optymalizacja „logity tylko z ostatniego wiersza” nie działa, bo każdy `forward` ma jeden wiersz.
- Infrastruktura batcha dodała naiwny `batch_matmul` i kopie `contiguous`; w HEAD jest skrót `if n_batch == 1 { reshape }` z „TODO: this specialase might be able to unify with the general case”.

**Jak przenieść do innych silników.** Batched prefill wymaga trzech rzeczy naraz: wymiaru batch we wszystkich operacjach, maski przyczynowej w softmax attention i GEMM, który ładuje kafel wag raz dla wielu tokenów. Bez maski wynik jest błędny, a bez GEMM zysk jest mały, bo wagi i tak są czytane raz na token. Logity tylko dla ostatniej pozycji to osobny, prosty zysk.

**Przydatność dla unpolar.** Brak. llama.cpp liczy prefill w ubatchach (`n_ubatch` 64 lub 128 na iOS) z maską KQ i `mul_mat` na kaflach, a logity tylko dla pozycji oznaczonych w batchu; unpolar czyta softmax tylko z ostatniej pozycji. Lekcja z crabml dotyczy kolejności prac, nie techniki do przeniesienia.

### T10. Kernele AVX2 i wybór ścieżki SIMD w czasie kompilacji

![T10: Kernele AVX2 i wybór ścieżki SIMD w czasie kompilacji](crabml--crabml/t10.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`2d46b237ca7a`](https://github.com/crabml/crabml/commit/2d46b237ca7aec7f3d9c1a55edb65f8132f8d13e) pierwszy kernel AVX2 i wzorzec `cfg`, [`416b93bda91e`](https://github.com/crabml/crabml/commit/416b93bda91ea94b328fc4622d52cdff4ada5d40) Q8_0 na x86_64, [`1a1c989f124d`](https://github.com/crabml/crabml/commit/1a1c989f124d70577f0680408987f70b0199665e) iloczyn Q8_0 na helperach z ggml, [`e97e0cc8e429`](https://github.com/crabml/crabml/commit/e97e0cc8e429d7ea58017bf58d1a0ed65a49ac1b) dwa akumulatory, [`f6f470d632bf`](https://github.com/crabml/crabml/commit/f6f470d632bffe2f5ddf5e9c7612220fb6acfaaf) ogon z błędem `abs.last()`, [`dabe42fcef86`](https://github.com/crabml/crabml/commit/dabe42fcef864601ed48ad345e0069db45c6faf5) Q4_1 kompiluje się, wzór `m + s` zostaje, [`a9db7974fc7e`](https://github.com/crabml/crabml/commit/a9db7974fc7e99686cbca1054003f54645f0ea3c) naprawa builda i ogona, [`a8615ea2abcf`](https://github.com/crabml/crabml/commit/a8615ea2abcf25b0923c54df79dd5d9a119d5b81) Q4_0 z candle, [`404981de322d`](https://github.com/crabml/crabml/commit/404981de322d9c108aaa0d4983998b2318a8ad7b) job CI z AVX2, [`0151f893c2ef`](https://github.com/crabml/crabml/commit/0151f893c2ef86192bfb24fc7823779391bf0ea3) Q8_K, [`db55e53884a4`](https://github.com/crabml/crabml/commit/db55e53884a4740e0cd68e208c0ec4b3892bc97b) Q5_0 i Q5_1 |
| PR | [#41](https://github.com/crabml/crabml/pull/41), [#42](https://github.com/crabml/crabml/pull/42), [#43](https://github.com/crabml/crabml/pull/43), [#118](https://github.com/crabml/crabml/pull/118), [#130](https://github.com/crabml/crabml/pull/130), [#168](https://github.com/crabml/crabml/pull/168), [#208](https://github.com/crabml/crabml/pull/208), [#209](https://github.com/crabml/crabml/pull/209), [#210](https://github.com/crabml/crabml/pull/210), [#213](https://github.com/crabml/crabml/pull/213), [#215](https://github.com/crabml/crabml/pull/215) |
| unpolar | **brak**: Kernele AVX2 crabml nie wnoszą nic ponad to, co ggml już ma dla x86 na Windowsie i Linuksie. |

**Problem.** Do PR #41 attention na x86_64 kończyło się `unimplemented!("non aarch64 is not supported yet")`. Silnik potrzebował kerneli AVX2 dla tych samych formatów co na ARM.

**Mechanizm.**
- Każdy kernel ma dispatcher z trzema blokami `#[cfg(all(target_arch, target_feature))]`: NEON, AVX2 i skalarny fallback. W HEAD nie ma `is_x86_feature_detected!` ani `#[target_feature(enable)]` na kernelach, więc ścieżkę wybiera wyłącznie `RUSTFLAGS`.
- [`1a1c989f124d`](https://github.com/crabml/crabml/commit/1a1c989f124d70577f0680408987f70b0199665e) (PR [#43](https://github.com/crabml/crabml/pull/43), „Inspired a lot by ggml”): iloczyn Q8_0 × Q8_0 przez sztuczkę ze znakiem (`_mm256_sign_epi8`), `_mm_maddubs_epi16`, `_mm_madd_epi16`, `_mm256_cvtepi32_ps` i `_mm256_fmadd_ps` ze skalą bloku. [`e97e0cc8e429`](https://github.com/crabml/crabml/commit/e97e0cc8e429d7ea58017bf58d1a0ed65a49ac1b) (PR [#118](https://github.com/crabml/crabml/pull/118)) dodaje drugi akumulator (wiadomość „refactor vec_dot_q8_0_q8_0 for better paralism”).
- [`a8615ea2abcf`](https://github.com/crabml/crabml/commit/a8615ea2abcf25b0923c54df79dd5d9a119d5b81) (PR [#209](https://github.com/crabml/crabml/pull/209)) portuje Q4_0 z candle; [`0151f893c2ef`](https://github.com/crabml/crabml/commit/0151f893c2ef86192bfb24fc7823779391bf0ea3) i [`db55e53884a4`](https://github.com/crabml/crabml/commit/db55e53884a4740e0cd68e208c0ec4b3892bc97b) dodają Q8_K oraz Q5_0 i Q5_1.
- [`404981de322d`](https://github.com/crabml/crabml/commit/404981de322d9c108aaa0d4983998b2318a8ad7b) (PR [#210](https://github.com/crabml/crabml/pull/210)) dodaje do CI joby z `RUSTFLAGS=-C target-feature=+avx2`; wcześniej CI budował bez flag, więc kod pod `cfg(avx2)` nie był nawet kompilowany.

**Efekt.** PR #41: „This PR adds the very basic x86-64 AVX2 support. I can get `178.91791 tokens/s, 2 threads` `298.54083 tokens/s, 32 threads`”, bez modelu i sprzętu; wcześniej x86 kończyło się panic, więc nie ma punktu odniesienia. Issue #110 (x86_64, procesor niepodany, `open-llama-3b-q8_0.gguf`, 2 wątki): crabml „1.638535 tokens/s” wobec llama.cpp „8.16 tokens per second” i komentarz „1.6tok/s vs 8tok/s, there're still a long way to go”. W tym samym issue współautor kernela AVX2 po profilowaniu: „It seems that the q8_0 part only occupies a few CPU usage, which is not the bottleneck, IMO.” PR #209: „its performance is not ready to make a PR”.

**Koszty i ograniczenia.**
- Build AVX2 nie kompilował się czterokrotnie: po [`79bedbf8f6eb`](https://github.com/crabml/crabml/commit/79bedbf8f6eb7f49d42523f4aa2c17c38026efa3) przez 5 dni (naprawa [`85129f12e832`](https://github.com/crabml/crabml/commit/85129f12e832a19ba58f9a2dcbf1ac898b9df8b1)), po [`6959a8acaf53`](https://github.com/crabml/crabml/commit/6959a8acaf533a2097f4ace1332a4d234c91634f) przez 6 dni (naprawa [`62ea10baf23a`](https://github.com/crabml/crabml/commit/62ea10baf23a81d0771077977e066860ab2bf4fb)), Q4_1 AVX2 z [`baada0bdbb3a`](https://github.com/crabml/crabml/commit/baada0bdbb3a283fbff0d3a841f62948460c937b) przez 4 dni (naprawa [`dabe42fcef86`](https://github.com/crabml/crabml/commit/dabe42fcef864601ed48ad345e0069db45c6faf5)) i po [`b530ce658410`](https://github.com/crabml/crabml/commit/b530ce658410799a8aa7a7bcf918e33762719264) przez 223 dni, do [`a9db7974fc7e`](https://github.com/crabml/crabml/commit/a9db7974fc7e99686cbca1054003f54645f0ea3c) („fix: intel avx2”).
- Błędy wyników: [`f6f470d632bf`](https://github.com/crabml/crabml/commit/f6f470d632bffe2f5ddf5e9c7612220fb6acfaaf) w ogonie liczył `let b = abs.last()`, czyli a·a zamiast a·b dla ostatniego bloku, od 2024-03-18 do [`a9db7974fc7e`](https://github.com/crabml/crabml/commit/a9db7974fc7e99686cbca1054003f54645f0ea3c) (2024-12-28); test „1*1” by to wykrył, ale nie był uruchamiany z `+avx2`. Q4_1 AVX2 w HEAD liczy `summs += f16::to_f32(ab0.m) + f16::to_f32(bb0.s)` zamiast iloczynu `m·s` (sprawdzone w `buf_q4_1.rs`). Q5_0 AVX2 z [`db55e53884a4`](https://github.com/crabml/crabml/commit/db55e53884a4740e0cd68e208c0ec4b3892bc97b): w tej analizie część całkowita kernela i fallbacku z HEAD, przepisana do osobnego programu, dała dla 1 000 losowych bloków 1 000 rozbieżności.
- Interpretacja z kodu: guard w Q4_0 AVX2 (`abs.len() % 32 != 0`) liczy bloki, a candle liczy elementy, więc AVX2 włącza się tylko przy `k % 1024 == 0`.
- Sprawdzone w tej analizie na rustc 1.95.0 (nie na przypiętym `nightly-2024-12-31`): `-C target-feature=+avx2` nie włącza `fma`, więc `_mm256_fmadd_ps` kompiluje się do wywołania funkcji zamiast instrukcji.

**Jak przenieść do innych silników.** Dla silników z kernelami SIMD per architektura: (1) wybierać ścieżkę w runtime (wykrycie cech CPU raz, kernele z `#[target_feature(enable = "avx2,fma")]`), albo, przy wyborze w czasie kompilacji, (2) mieć job CI z każdą kombinacją flag, także dla lintera, i (3) test różnicowy każdego kernela SIMD przeciw fallbackowi na losowych blokach, z nieparzystą liczbą bloków. Port helperów z innego projektu wymaga sprawdzenia jednostek (bloki czy elementy) i gałęzi (`__AVX__` czy `__AVX2__`).

**Przydatność dla unpolar.** Brak. Kernele AVX2 crabml nie wnoszą nic ponad to, co ggml już ma dla x86 na Windowsie i Linuksie.

### T11. Tablice exp i GELU indeksowane bitami f16 oraz tańszy RoPE

![T11: Tablice exp i GELU indeksowane bitami f16 oraz tańszy RoPE](crabml--crabml/t11.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`1c7f2b940cd8`](https://github.com/crabml/crabml/commit/1c7f2b940cd89135e1c0f4c6be630242e9f08c8a) tablica `exp` dla softmax i SiLU oraz kąt RoPE przez mnożenie, [`b2e7cd131c6b`](https://github.com/crabml/crabml/commit/b2e7cd131c6b5c7245048af65e21d88406b5cfa7) tablica `exp` w samplerze, [`62ea10baf23a`](https://github.com/crabml/crabml/commit/62ea10baf23a81d0771077977e066860ab2bf4fb) tablica GELU |
| PR | [#31](https://github.com/crabml/crabml/pull/31), [#85](https://github.com/crabml/crabml/pull/85), [#164](https://github.com/crabml/crabml/pull/164) |
| unpolar | **brak**: przybliżenie przez f16 wymagało tolerancji testów od 1e-3 do 1e-1, a budżet 0,01 jest prawie zużyty |

**Problem.** `exp` w softmax i SiLU oraz `tanh` w GELU liczone skalarnie dla każdego elementu, a RoPE liczył `powf` dla każdej pary wymiarów w każdej głowie.

**Mechanizm.**
- [`1c7f2b940cd8`](https://github.com/crabml/crabml/commit/1c7f2b940cd89135e1c0f4c6be630242e9f08c8a) (PR [#31](https://github.com/crabml/crabml/pull/31)): `CpuTensorDevice::init_exp_cache` buduje tablicę 65 536 wartości f16: dla każdego wzorca bitów `i` wpis `f16(exp(f16::from_bits(i)))`. `exp_f32_cached(x)` zaokrągla `x` do f16 i czyta `cache[bits]`. Używają tego softmax i SiLU; [`b2e7cd131c6b`](https://github.com/crabml/crabml/commit/b2e7cd131c6b5c7245048af65e21d88406b5cfa7) (PR [#85](https://github.com/crabml/crabml/pull/85)) także softmax w samplerze, a [`62ea10baf23a`](https://github.com/crabml/crabml/commit/62ea10baf23a81d0771077977e066860ab2bf4fb) tablicuje całe GELU (leniwie przez `OnceLock`).
- RoPE: zamiast `10000^(−2i/head_dim)` dla każdej pary liczy `s = 10000^(−2/head_dim)` raz i mnoży kąt przez `s` po każdej parze (`rope_llama` w `cpu/primitives/rope.rs`).

**Efekt.** Commity i PR nie podają pomiarów czasu. Interpretacja z rozmiaru: tablica zajmuje 128 KiB.

**Koszty i ograniczenia.**
- Ten sam commit zmienia testy: softmax i SiLU z `assert_eq!` na `epsilon = 1e-3`, porównanie CPU z WGPU dla `q_roped` z `1e-5` na `1e-2`, dla `final_rmsnorm` z `1e-4` na `1e-2`; [`1752007e4fe6`](https://github.com/crabml/crabml/commit/1752007e4fe662f8eb1f62765df61d5a2a87b270) zmienia test SiLU z `1e-3` na `1e-1`.
- Interpretacja: przy |x| ≈ 10 odstęp między sąsiednimi f16 to 2⁻⁷, co daje ok. 0,8% błędu względnego `exp`; wynik w f16 ma ok. 3 cyfry znaczące. Dla `x − max` poniżej ok. −16,6 wynik to 0.
- Odczyt jest skalarny (jeden losowy dostęp do 128 KiB na element), więc z wektorowym `exp` tablica może przegrać.
- `rope_neox` w HEAD nadal liczy `powf`; `cos` i `sin` są liczone dla każdej głowy osobno.

**Jak przenieść do innych silników.** Tablica funkcji po bitach f16 ma sens tam, gdzie brakuje wektorowej `exp`, a wynik i tak trafia do f16. Wymaga budżetu dokładności i testów z tolerancją dobraną z góry, nie po fakcie. RoPE: kąty liczyć raz na pozycję i współdzielić między głowami oraz między Q i K.

**Przydatność dla unpolar.** Brak. ggml na ARM ma wektorowe `ggml_v_expf` i `ggml_v_silu`; zamiana na tablicę f16 dodałaby błąd rzędu 1e-3 na element, a różnica między platformami zużywa już 9,675e-03 z budżetu 0,01 na prawdopodobieństwach.

### T12. Formaty wag GGUF i skalarne kernele K-quants

![T12: Formaty wag GGUF i skalarne kernele K-quants](crabml--crabml/t12.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`aefca2ed7d00`](https://github.com/crabml/crabml/commit/aefca2ed7d0070d8038f2b8948cb1196eca04b81) Q4_0, [`071dea4b50b5`](https://github.com/crabml/crabml/commit/071dea4b50b5fffe41a8c29bf681ae2a94ee01dc) Q4_1, [`249a72595e37`](https://github.com/crabml/crabml/commit/249a72595e37f1c776502a2fc32aae2add2a0716) Q5_1, [`74787923522c`](https://github.com/crabml/crabml/commit/74787923522c42428ef75b048b3bdb871337128f) Q5_0, [`7e0170e4a96e`](https://github.com/crabml/crabml/commit/7e0170e4a96e63c52968ef5ae0be688f55f25f44) Q2_K, [`e2b2b9edc669`](https://github.com/crabml/crabml/commit/e2b2b9edc6696469528f4960804366238ea832ba) poprawka Q2_K, [`14d2075c9752`](https://github.com/crabml/crabml/commit/14d2075c97520e690292c9b4dcb92ad32f084807) Q6_K, [`be632266dad2`](https://github.com/crabml/crabml/commit/be632266dad2c270cc28a6d24798badcc5345fac) Q4_K, [`c9f7149706b7`](https://github.com/crabml/crabml/commit/c9f7149706b78ae19065f2d754fe386e6998b36d) Q3_K i regresja Q2_K, [`8d22a2903734`](https://github.com/crabml/crabml/commit/8d22a2903734d605a18a4376aedad2c36befcf3b) Q5_K |
| PR | [#63](https://github.com/crabml/crabml/pull/63), [#65](https://github.com/crabml/crabml/pull/65), [#89](https://github.com/crabml/crabml/pull/89), [#96](https://github.com/crabml/crabml/pull/96), [#93](https://github.com/crabml/crabml/pull/93), [#102](https://github.com/crabml/crabml/pull/102), [#98](https://github.com/crabml/crabml/pull/98), [#117](https://github.com/crabml/crabml/pull/117), [#105](https://github.com/crabml/crabml/pull/105), [#140](https://github.com/crabml/crabml/pull/140) |
| unpolar | **brak**: unpolar używa tylko Q8_0; niższe formaty są zabronione |

**Problem.** Pliki GGUF z Hugging Face są w wielu formatach; bez nich silnik uruchamia tylko Q8_0 i f32, a plik „Q2_K” zawiera też tensory Q3_K i Q4_K.

**Mechanizm.**
- Każdy format to wariant enuma `CpuTensorBuf` ze strukturą bloku zgodną bajt w bajt z GGUF, `dequantize` blokami i `vec_dot` z partnerem z T1. Bity na wagę z rozmiaru struktur: Q8_0 8,5; Q6_K 6,5625; Q5_1 6,0; Q5_0 i Q5_K 5,5; Q4_1 5,0; Q4_0 i Q4_K 4,5; Q3_K 3,4375; Q2_K 2,625.
- Formaty z blokiem 32 dostały kernele NEON i AVX2 (T2, T10). K-quants (Q2_K … Q6_K) mają tylko kernele skalarne, zgodnie z zaleceniem z issue #75: „you can just implement the 'fallback' version (no SIMD) of code which is easier to be implemented”. Q4_K i Q6_K akumulują w f32 przez `aux32`, jak generyczna wersja ggml.
- README w HEAD: „`Q8_0`， `Q4_0`， `Q4_1` are currently the most recommended quantization methods on CPUs!”

**Efekt.** Commity i PR nie podają pomiarów szybkości ani dokładności modeli. PR #98: „I still need to check the correctness of this implementation, although gemma 2b Q6K can already run.”

**Koszty i ograniczenia.**
- Każdy format to dziesięć gałęzi `match` w `cpu/buf/api.rs`; zła para wychodzi w runtime jako `unreachable!()`.
- Znane problemy w HEAD (sprawdzone w kodzie): `buf_q5_k.rs` ma `println!` w pętli `vec_dot` i w `dequantize`; w `buf_q2_k.rs` suma minimów to znowu `summs += bsum * (sc >> 4) as i16`, bo [`c9f7149706b7`](https://github.com/crabml/crabml/commit/c9f7149706b78ae19065f2d754fe386e6998b36d) cofnął poszerzenie do i32 z [`e2b2b9edc669`](https://github.com/crabml/crabml/commit/e2b2b9edc6696469528f4960804366238ea832ba). Interpretacja: suma 16 iloczynów do ±30 480 przekracza zakres i16, a profil release nie sprawdza przepełnień.
- Interpretacja z porównania z układem `block_q5_K` w ggml: `BlockQ5K` w crabml ma pola w odwrotnej kolejności, więc prawdziwe pliki Q5_K byłyby czytane błędnie; testy używają tylko własnej kwantyzacji crabml.
- Kilka testów kwantyzacji ma wyłączone asercje („temporarily pass the diff assertion at present.”).

**Jak przenieść do innych silników.** Struktury bloków zgodne z formatem pliku, dekwantyzacja blokami, iloczyn z 8-bitowym partnerem. Każdy nowy format potrzebuje testu na prawdziwym pliku GGUF (nie tylko na własnej kwantyzacji) i testu przepełnienia z ekstremalnymi sumami.

**Przydatność dla unpolar.** Brak. unpolar dopuszcza tylko Q8_0 (D20 MODEL-04), a llama.cpp obsługuje te formaty z kernelami SIMD.

### T13. Czat z KV cache zachowanym między turami

![T13: Czat z KV cache zachowanym między turami](crabml--crabml/t13.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`57b0fd1eb1d3`](https://github.com/crabml/crabml/commit/57b0fd1eb1d3be7d26b285d1f2c1769b355bd72e) tryb czatu: prefill wielokrotny, pozycja z długości cache |
| PR | [#150](https://github.com/crabml/crabml/pull/150) |
| unpolar | **brak**: unpolar już kopiuje stan elementu dla pytania (`llama_memory_seq_cp`) i nie prowadzi rozmowy |

**Problem.** W czacie każda tura dokleja wiadomość do historii; prefill całej historii co turę rośnie kwadratowo z długością rozmowy.

**Mechanizm.**
- [`57b0fd1eb1d3`](https://github.com/crabml/crabml/commit/57b0fd1eb1d3be7d26b285d1f2c1769b355bd72e) („feat: Add chat support”, PR [#150](https://github.com/crabml/crabml/pull/150), wiadomość „allow prefill called multiple times”): runner żyje przez całą rozmowę, KV cache nie jest czyszczony, a pozycją jest `kv_cache_len()` (długość cache, `key_cache[0].shape()[1]`).
- `Llama2Chat::reply` owija szablonem tylko nową wiadomość, BOS tylko w pierwszej turze (`bos = kv_cache_len() == 0`), system prompt tylko w pierwszej turze; `prefill` sprawdza `assert_eq!(next_pos, base_pos + prompt_tokens.len())`.
- `finish()`: „the reply might ended with <eos>, but not <end_of_turn>, so we need to append the <end_of_turn>”.

**Efekt.** Commit nie podaje pomiarów. Interpretacja: koszt tury jest proporcjonalny do nowej wiadomości, nie do historii.

**Koszty i ograniczenia.**
- Interpretacja z kodu: ostatni wygenerowany token nie trafia do cache, bo `forward` robi dopiero następna iteracja `generate`.
- Brak kontroli przepełnienia kontekstu w prefillu (PR #150 zostawia niezaznaczone „check context length on prefilling”) i brak przycinania historii.

**Jak przenieść do innych silników.** Dla silników z jedną rozmową na proces: trzymać KV cache między turami, liczyć prefill tylko nowej wiadomości, pozycję brać z długości cache i domykać turę znacznikiem końca, jeśli model skończył na EOS. Do tego limit kontekstu z okienkiem albo podsumowaniem.

**Przydatność dla unpolar.** Brak. unpolar dekoduje stan elementu raz i kopiuje go dla pytania przez `llama_memory_seq_cp` (D30 §30.5); nie generuje tekstu i nie prowadzi rozmowy.

### T14. Backend WebGPU i jeden kod modelu dla wszystkich backendów

![T14: Backend WebGPU i jeden kod modelu dla wszystkich backendów](crabml--crabml/t14.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`f04b06f30788`](https://github.com/crabml/crabml/commit/f04b06f307884e8910277b6bb0e803ed6744fa18) szkic wgpu, [`d2a079c78b6d`](https://github.com/crabml/crabml/commit/d2a079c78b6d7305f3ab3ec7169e442bef5c8f5a) GEMV, RoPE i KV cache na GPU, [`a428bd55b68c`](https://github.com/crabml/crabml/commit/a428bd55b68ca21943022ab24a9adab8cdf1c573) cały model na wgpu, [`eed92d16de70`](https://github.com/crabml/crabml/commit/eed92d16de70d41781005c14e41370b541c2e76c) GEMV na `vec4`, [`0cbf2b9d9dcb`](https://github.com/crabml/crabml/commit/0cbf2b9d9dcbbf66d45d298c3f64be098f9e8ca6) 4 wiersze na wątek, [`29f55f054087`](https://github.com/crabml/crabml/commit/29f55f054087617ab8f74af95cfcf269e446071b) wybór urządzenia w CLI |
| PR | [#18](https://github.com/crabml/crabml/pull/18), [#21](https://github.com/crabml/crabml/pull/21), [#22](https://github.com/crabml/crabml/pull/22), [#23](https://github.com/crabml/crabml/pull/23), [#26](https://github.com/crabml/crabml/pull/26), [#104](https://github.com/crabml/crabml/pull/104) |
| unpolar | **częściowa**: Backend WebGPU jest drogą do przeglądarek; llama.cpp ma własny backend WebGPU, więc z crabml zostaje tylko wzorzec jednego kodu modelu i zysk jest pośredni. |

**Problem.** README stawia cel „Runs on browsers, desktops, and servers everywhere with the help of **WebGPU**”. Model musi działać na CPU i GPU bez dwóch implementacji.

**Mechanizm.**
- Trait `Tensor` z typem urządzenia (`type DeviceRef`) i metodami operacji; model to `impl<T: Tensor> Llama2Runner<T>`, więc wywołania rozwiązuje kompilator (monomorfizacja), bez `dyn`. Trzy implementacje: `CpuTensor<'a>`, `WgpuTensor`, `VulkanTensor` (T15).
- Wagi na GPU idą przez model CPU: `GpuLlamaModel::from_cpu` kopiuje każdy tensor, a `convert_cpu_tensor` przyjmuje tylko f32, inaczej błąd „unsupported tensor type on gpu”. Plan „q8 quantization on webgpu” z `TODO.md` nie został zrealizowany.
- GEMV (`sgemv.wgsl`): [`eed92d16de70`](https://github.com/crabml/crabml/commit/eed92d16de70d41781005c14e41370b541c2e76c) czyta A i B jako `array<vec4<f32>>` i liczy `dot`; [`0cbf2b9d9dcb`](https://github.com/crabml/crabml/commit/0cbf2b9d9dcbbf66d45d298c3f64be098f9e8ca6) („vectorized GEMV in GPU”) daje każdemu wątkowi cztery wiersze i jeden odczyt wektora na cztery `dot`, workgroup 8 wątków = 32 wiersze. Wątki nie dzielą się redukcją po K.
- Każda operacja w wgpu: nowy bufor parametrów `STORAGE`, `create_compute_pipeline` (bez cache), `create_bind_group`, jeden dispatch i `queue.submit`. Host czeka tylko przy eksporcie logitów (staging buffer i `poll(Wait)`).

**Efekt.** Historia nie zawiera pomiarów GPU. Jedyna ocena to „still dog slow” w PR #13 (graf, nie GPU). PR #104: „sadly, my VM have not GPU, so I cann't test Wgpu”. Test GPU używa modelu `tinyllamas-stories-15m-f32`.

**Koszty i ograniczenia.**
- Wagi f32 to czterokrotność pamięci Q8_0, a GEMV jest ograniczony przepustowością pamięci (interpretacja).
- Interpretacja z kodu: tworzenie pipeline'u, bufora i bind group przy każdej operacji to narzut CPU, który przy małym modelu dominuje nad czasem kerneli; nie ma łączenia wielu dispatchy w jednym command buffer ani fuzji.
- Każda metoda traitu to jeden kernel, więc trait blokuje fuzję operacji i planowanie pamięci.

**Jak przenieść do innych silników.** Generyczny kod modelu nad traitem tensora jest tani w utrzymaniu przy dwóch–trzech backendach. Na GPU trzeba od początku: cache pipeline'ów, parametry w uniform albo push constants, nagrywanie wielu dispatchy w jednym command buffer, wagi skwantyzowane z dekwantyzacją w shaderze. Silniki przeglądarkowe zyskają najwięcej na tym ostatnim, bo limit pamięci karty w przeglądarce jest niski.

**Przydatność dla unpolar.** Częściowa. Backend WebGPU jest drogą do przeglądarek; llama.cpp ma własny backend WebGPU, więc z crabml zostaje tylko wzorzec jednego kodu modelu i zysk jest pośredni.

### T15. Backend Vulkan z prekompilowanymi pipeline'ami i push constants

![T15: Backend Vulkan z prekompilowanymi pipeline'ami i push constants](crabml--crabml/t15.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`194609e88b10`](https://github.com/crabml/crabml/commit/194609e88b107b37220bf439031737a906877fac) szkielet `VulkanDevice` i `VulkanTensor`, [`76febc18e908`](https://github.com/crabml/crabml/commit/76febc18e9087aac44264b9d9efe4c1685bbad97) push constants i jeden shader arytmetyki, [`87063bb5f09a`](https://github.com/crabml/crabml/commit/87063bb5f09ab03090a02c8ffae54672396cd1b9) SiLU, GELU, softmax, RMSNorm, RoPE, [`b1c773396347`](https://github.com/crabml/crabml/commit/b1c77339634774a7f66b643aef8cc46ef58eb950) kopie i `contiguous`, [`a83d61c46c50`](https://github.com/crabml/crabml/commit/a83d61c46c50b194840b5a0354a4d7630ebb9192) `concatenate` dla KV cache, [`d5aa9a237b6d`](https://github.com/crabml/crabml/commit/d5aa9a237b6dc7a7109a71a1d7df85072b9e7c96) GEMV i `batch_matmul`, [`ae564f6e9dc3`](https://github.com/crabml/crabml/commit/ae564f6e9dc31caf69314f5cbcf0595f1c3eea52) test modelu przechodzi |
| PR | [#184](https://github.com/crabml/crabml/pull/184), [#193](https://github.com/crabml/crabml/pull/193), [#196](https://github.com/crabml/crabml/pull/196), [#197](https://github.com/crabml/crabml/pull/197), [#198](https://github.com/crabml/crabml/pull/198), [#199](https://github.com/crabml/crabml/pull/199), [#200](https://github.com/crabml/crabml/pull/200) |
| unpolar | **częściowa**: Prekompilowane pipeline'y Vulkana z push constants dotyczą Windowsa, Linuksa i Androida; to wzorzec do porównania z backendem Vulkan llama.cpp, bez pomiarów w commitach. |

**Problem.** wgpu płaci przy każdej operacji za pipeline i bufor parametrów (T14). Vulkan daje bezpośrednią kontrolę nad tymi kosztami.

**Mechanizm.**
- Shadery GLSL są kompilowane do SPIR-V przy budowie crate'a (`vulkano_shaders::shader!`), a `load_compute_pipeline` trzyma pipeline'y w `HashMap`.
- [`76febc18e908`](https://github.com/crabml/crabml/commit/76febc18e9087aac44264b9d9efe4c1685bbad97) (PR [#193](https://github.com/crabml/crabml/pull/193)): parametry przez push constants zamiast bufora; jeden shader `arithmetic` dla `+ - * /` z kodem operacji ASCII (`op: '+' as u32`) i opcjonalnym skalarem.
- Każda operacja: `PersistentDescriptorSet`, command buffer `OneTimeSubmit` z jednym dispatchem i `flush()` bez czekania. Host czeka na fence tylko przy uploadzie każdego tensora wag i przy odczycie logitów.
- Shadery przepisano z WGSL; PR #196: „the vulkan support is still wip, thanks GPT-4o help me rewrite the shaders from the wgpu side.” [`ae564f6e9dc3`](https://github.com/crabml/crabml/commit/ae564f6e9dc31caf69314f5cbcf0595f1c3eea52) poprawia `OP_MUL` i `OP_DIV`, które zapisywały do `bufB` zamiast `bufA`.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.**
- Tylko f32 (`assert!(dtype == GGMLType::F32, "wgpu tensor only support F32 yet")`, komunikat skopiowany z wgpu).
- W HEAD CLI nie oferuje Vulkana; backend działa tylko w teście `test_generate_f32_gpu`.
- Interpretacja z kodu: GELU w `gelu.glsl` i `gelu.wgsl` liczy `0.5 * x * tanh(1.0 + …)` zamiast `0.5 * x * (1.0 + tanh(…))`, choć komentarz w WGSL ma poprawny wzór; testy GPU używają Llamy z SiLU.
- Interpretacja: jeden dispatch na command buffer zostawia narzut submitu.

**Jak przenieść do innych silników.** Na Vulkanie: pipeline'y kompilowane raz, parametry w push constants, a dalej nagrywanie całego forward w jeden command buffer z barierami między zależnymi dispatchami. Test porównujący pośrednie tensory z CPU (jak `debug_named_tensor` w crabml) szybko łapie błędy portu shaderów.

**Przydatność dla unpolar.** Częściowa. Prekompilowane pipeline'y Vulkana z push constants dotyczą Windowsa, Linuksa i Androida; to wzorzec do porównania z backendem Vulkan llama.cpp, bez pomiarów w commitach.

### T16. Metryki czasu per operator i per wątek

![T16: Metryki czasu per operator i per wątek](crabml--crabml/t16.svg)

| | |
| --- | --- |
| Kategoria | `tooling` |
| Commity | [`bee56097b625`](https://github.com/crabml/crabml/commit/bee56097b6256d532ddef016aa22610b67ccf3be) `TensorDeviceMetrics` i `TimeMetric`, [`6cb68ef52054`](https://github.com/crabml/crabml/commit/6cb68ef5205431a16b3484be2254c76fdba14b46) czas `add`, [`1585b3760d83`](https://github.com/crabml/crabml/commit/1585b3760d83f0447665ddff2d09eb0969d99707) sortowanie i kolejne prymitywy, [`daa290e3ee17`](https://github.com/crabml/crabml/commit/daa290e3ee179d59756973fc0d2c0a647e2000f2) osobne metryki prefill i decode, [`1752007e4fe6`](https://github.com/crabml/crabml/commit/1752007e4fe662f8eb1f62765df61d5a2a87b270) wiersz `non_matmul`, [`1cd4f227f5cb`](https://github.com/crabml/crabml/commit/1cd4f227f5cb1cf460b6901f5a6590e17029fe88) czas każdego wątku GEMV |
| PR | [#30](https://github.com/crabml/crabml/pull/30), [#74](https://github.com/crabml/crabml/pull/74), [#95](https://github.com/crabml/crabml/pull/95), [#144](https://github.com/crabml/crabml/pull/144), [#145](https://github.com/crabml/crabml/pull/145), [#146](https://github.com/crabml/crabml/pull/146) |
| unpolar | **brak**: narzędzie diagnostyczne, nie zmienia czasu ani pamięci |

**Problem.** Bez rozbicia czasu na operacje nie wiadomo, czy optymalizować GEMV, attention czy resztę.

**Mechanizm.**
- `TimeMetric` (w HEAD `Arc<AtomicU64>` w nanosekundach) i guard: `let _t = metrics.matmul_walltime.track();` dolicza czas przy wyjściu z zakresu.
- Liczniki dla każdego prymitywu (`matmul`, `matmul_quantize`, `batch_matmul`, `rms_norm`, `rope`, `softmax`, `concatenate`, `alloc`, `sample` i inne); `--verbose` wypisuje je po każdym tokenie posortowane malejąco.
- [`daa290e3ee17`](https://github.com/crabml/crabml/commit/daa290e3ee179d59756973fc0d2c0a647e2000f2) (PR [#144](https://github.com/crabml/crabml/pull/144)) zrzuca i zeruje metryki po prefillu, więc prefill i decode mają osobne rozkłady; [`1752007e4fe6`](https://github.com/crabml/crabml/commit/1752007e4fe662f8eb1f62765df61d5a2a87b270) dodaje wiersz `non_matmul` = forward − matmul − batch_matmul.
- [`1cd4f227f5cb`](https://github.com/crabml/crabml/commit/1cd4f227f5cb1cf460b6901f5a6590e17029fe88) mierzy czas każdego wątku GEMV; „the difference represents the cost of thread synchronization cost” (różnica między całością a najdłuższym wątkiem).

**Efekt.** Żaden commit nie zapisuje wyników tych liczników. W HEAD czasy wątków są mierzone w `gemv_dense_2d_2d`, ale nikt ich nie odczytuje.

**Koszty i ograniczenia.** Dwa odczyty zegara i atomowe dodawanie na każdą operację; przy setkach operacji na token to mały, ale stały narzut (interpretacja).

**Jak przenieść do innych silników.** Licznik z guardem na każdą operację, rozdzielenie prefill i decode, a dla operacji wielowątkowych czas najdłuższego wątku wobec całości. Wyniki warto zapisywać w PR razem ze sprzętem i modelem, czego crabml nie robił.

**Przydatność dla unpolar.** Brak jako optymalizacja. Rozkład czasu prefillu na operacje (GEMV, Gated DeltaNet, attention) na iPhonie wskazałby, co przyspieszać, ale to pomiar, nie technika.

## Ślepe zaułki i regresje

- **Graf obliczeń i maszyna op-code (2023-09 – 2023-11).** Planer reużywający bufory według żywotności tensorów ([`32f87dc23cc4`](https://github.com/crabml/crabml/commit/32f87dc23cc4b90af51879034d8b5d7c86030445)) usunięto po czterech dniach. Zamiana maszyny op-code na trait ([`4e7c360a7af2`](https://github.com/crabml/crabml/commit/4e7c360a7af2b21b00db4cb77c9241534d9d89f6)) została cofnięta ([`13c73b586750`](https://github.com/crabml/crabml/commit/13c73b586750bdc887caa7e6afd7988cd35587c5)), a minutę później wszedł „tensor compute graph” ([`7bc47a146b11`](https://github.com/crabml/crabml/commit/7bc47a146b1104e9b322883fa7645d225335debd), opis PR: „still dog slow”), cofnięty po pięciu dniach ([`2111c3e781a5`](https://github.com/crabml/crabml/commit/2111c3e781a56db5d30f39190d12c58f5130214c)). Ostatecznie wygrał prosty trait ([`c354038d2fa4`](https://github.com/crabml/crabml/commit/c354038d2fa498fca045857dc62a846cb37db884)). Żaden revert nie podaje powodu. Interpretacja: warstwa op-code wykonywała operacje od razu, alokowała zerowany bufor na każdy wynik i nie reużywała buforów, więc dodawała pośrednictwo bez zysku. Lekcja: graf opłaca się dopiero wtedy, gdy daje odroczone wykonanie, planowanie pamięci albo fuzję.
- **Aktywacje f16 dla GEMV.** [`a3ba4c9e9a46`](https://github.com/crabml/crabml/commit/a3ba4c9e9a46634031daa475af436ed3d90ea252) (PR #10): „the performance is not as expected”; zastąpione kwantyzacją aktywacji do Q8_0 (T1).
- **rayon.** Benchmark z [`98bbea512d0d`](https://github.com/crabml/crabml/commit/98bbea512d0d131c526a65e326522a08537e751d) pokazał wersję równoległą wolniejszą od pętli (40 225 wobec 35 747 ns/iter); po strojeniu ziarna rayon zastąpiła własna pula (T4).
- **Wątek drukujący i jemalloc.** [`b2e7cd131c6b`](https://github.com/crabml/crabml/commit/b2e7cd131c6b5c7245048af65e21d88406b5cfa7) (PR #85): jemalloc „not actually made a observable performance improvement though”, a największy zysk dało buforowanie: „buffer the flush every token (it seems that this change improves most)”. Wątek drukujący usunął [`322bb684aefe`](https://github.com/crabml/crabml/commit/322bb684aefec6243a739c14b3af16a362995d7c) bez podania powodu; jemalloc został.
- **Powielanie K i V (#24).** [`61912865f4ed`](https://github.com/crabml/crabml/commit/61912865f4ed0e2656187a1f41ec048e09bcba7a) zastąpił widok bez kopii powielaniem; [`3cfc534b58b2`](https://github.com/crabml/crabml/commit/3cfc534b58b25f2ae52da13bdf9a5d70e5b8dd3b) to cofnął, a poprawne mapowanie głów weszło w [`901f380db4ab`](https://github.com/crabml/crabml/commit/901f380db4abbcea416407bf962d27805b49c256) (T8).
- **Specjalizowany `concatenate`.** PR #122: „made a specialized unrolled concatenate impl but looks not works, maybe remove it later”; w PR #145 commit „optimize concatenate” cofnięto przed merge.
- **Batched prefill.** Przygotowany w trzech PR-ach, wyłączony w [`1752007e4fe6`](https://github.com/crabml/crabml/commit/1752007e4fe662f8eb1f62765df61d5a2a87b270) („not enable batch yet”) i niewłączony do HEAD (T9).
- **`mlock` domyślnie włączony.** [`901f380db4ab`](https://github.com/crabml/crabml/commit/901f380db4abbcea416407bf962d27805b49c256) ustawił `default_value_t = true`, [`62ea10baf23a`](https://github.com/crabml/crabml/commit/62ea10baf23a81d0771077977e066860ab2bf4fb) dwa dni później „disable mlock by default”.
- **Q8_1 jako pełny format.** [`5c422badf34a`](https://github.com/crabml/crabml/commit/5c422badf34a2681c96847fc1c099c5b2fefe5a6) dał Q8_1 własny `vec_dot` i kwantyzację NEON/AVX2; [`41d91ed0c6f3`](https://github.com/crabml/crabml/commit/41d91ed0c6f30c981b3f2b39185b2cb9da04cc9b) sprowadził go do formatu pośredniego: „it seems that q8_1 is only used on intermediate quantization while matmul with Q4_1, Q5_1 models”.
- **Regresje w kernelach.** Build AVX2 zepsuty czterokrotnie, błędny ogon Q8_0 AVX2 przez dziewięć miesięcy, Q4_1 AVX2 z `m + s`, Q5_0 i Q5_1 SIMD niezgodne z fallbackiem, Q2_K z sumą w i16 po cofnięciu poprawki, `println!` w Q5_K (T10, T12). Wspólna przyczyna: brak testu różnicowego kerneli SIMD przeciw fallbackowi uruchamianego z każdą kombinacją flag.

## Lekcje dla innych silników

1. **Aktywacje 8-bitowe pod format wag i iloczyn całkowity** (lokalne CPU, mobilne): największy pojedynczy zysk w historii crabml. Warunek: kernel iloczynu int8 dla każdej pary formatów i kwantyzacja z zaokrągleniem do najbliższej.
2. **Test różnicowy każdej ścieżki SIMD** (każdy silnik z kernelami per architektura): kod pod nieaktywnym `cfg` nie jest kompilowany ani testowany. Job CI dla każdej kombinacji flag i test kernela przeciw fallbackowi na losowych blokach, z nieparzystą liczbą bloków, zatrzymałyby większość regresji crabml. Wybór kernela w runtime usuwa problem „zapomniane RUSTFLAGS” i FMA wywoływanego jako funkcja.
3. **Nie zerować świeżej pamięci stanu** (mobilne i przeglądarkowe, gdzie limitem jest pamięć fizyczna procesu): bufor KV rezerwowany na cały kontekst, ale pobierany od systemu bez zapisu, kosztuje tylko strony z zapisanymi tokenami. Warunek: odczyty ograniczone do zapisanych pozycji i alokator, który zwraca zerowe strony z systemu.
4. **Batched prefill to trzy zmiany naraz** (lokalne CPU i GPU): wymiar batch, maska przyczynowa i GEMM z kaflami wag. Sam wymiar batch bez maski jest błędny, a bez GEMM daje mało.
5. **Przybliżenia płacą dokładnością** (wszystkie): tablice f16 i akumulacja f16 w crabml szły w parze z poluzowaniem tolerancji testów z 1e-5 do 1e-2 albo z 1e-3 do 1e-1. Budżet dokładności trzeba ustalić przed optymalizacją.
6. **Trait „jedna metoda = jeden kernel”** (silniki z kilkoma backendami): prosty i tani przy CPU, ale na GPU blokuje fuzję, cache pipeline'ów i łączenie dispatchy; dla WebGPU od początku warto nagrywać cały forward.
7. **Pomiar z kontekstem** (wszystkie): crabml podawał tok/s bez sprzętu, liczby wątków i wartości sprzed zmiany, więc wpływu większości technik nie da się dziś ocenić.

## Metodologia i ograniczenia

- Historia główna (`git log --first-parent`) do HEAD [`db55e53884a4`](https://github.com/crabml/crabml/commit/db55e53884a4740e0cd68e208c0ec4b3892bc97b); jednostką jest commit squash albo zmergowany pull request. 111 commitów nie ma numeru PR w temacie (2023-09-10 – 2024-04-12): to głównie bezpośrednie commity z pierwszych tygodni projektu i edycje README.
- Pominięte automatycznie: 24 commity zmieniające tylko docs, CI lub testy. Pozostałe 219 przejrzane po temacie i katalogach.
- Przeczytane w całości (diff i opis PR): 81 z 81 kandydatów, w tym dwa commity dodane po głębokim czytaniu jako kontekst ([`901f380db4ab`](https://github.com/crabml/crabml/commit/901f380db4abbcea416407bf962d27805b49c256), [`602edb368bd9`](https://github.com/crabml/crabml/commit/602edb368bd945e5ab3a6f38d938f1a659f5b4df)). Cytowane są też commity spoza listy kandydatów, potrzebne do opisu napraw (np. [`85129f12e832`](https://github.com/crabml/crabml/commit/85129f12e832a19ba58f9a2dcbf1ac898b9df8b1), [`b530ce658410`](https://github.com/crabml/crabml/commit/b530ce658410799a8aa7a7bcf918e33762719264), [`c354038d2fa4`](https://github.com/crabml/crabml/commit/c354038d2fa498fca045857dc62a846cb37db884), [`57b0fd1eb1d3`](https://github.com/crabml/crabml/commit/57b0fd1eb1d3be7d26b285d1f2c1769b355bd72e)).
- Kontekst spoza commitów: issue #48, #75 i #110 oraz komentarz z PR #129, pobrane przez `gh`; cytowane w oryginale.
- Pomiary: tylko liczby z PR-ów i issue, bez sprzętu w PR-ach (sprzęt podaje tylko issue #110: M1). Żadna liczba nie izoluje jednej techniki.
- Sprawdzenia wykonane w tej analizie, opisane jako takie: test różnicowy kernela Q5_0 AVX2 z HEAD przeciw fallbackowi (1 000 losowych bloków, 1 000 rozbieżności, program poza repozytorium), kompilacja `_mm256_fmadd_ps` z `+avx2` na rustc 1.95.0. Pozostałe błędy w HEAD są ustalone czytaniem kodu: tam, gdzie to wniosek, tekst mówi „interpretacja”.
- Do ocen dla unpolar sprawdzono pliki llama.cpp w tagu b12110: `src/llama-memory.cpp`, `src/llama-kv-cache.cpp`, `src/llama-memory-recurrent.cpp`, `ggml/src/ggml.c`, `ggml/src/ggml-backend.cpp`, `ggml/src/ggml-cpu/ggml-cpu.c`, `ggml/src/ggml-cpu/arch/arm/quants.c`, `ggml/src/ggml-cpu/llamafile/sgemm.cpp`.
- Profil unpolar pochodzi z `unpolar-architecture` @ `7d286c8` (2026-12-03), dwa dni przed analizą.

## Wszystkie commity związane z wydajnością

| Data | Commit | Kategoria | Opis (z commita) | Technika |
| --- | --- | --- | --- | --- |
| 2025-01-04 | [`db55e53884a4`](https://github.com/crabml/crabml/commit/db55e53884a4740e0cd68e208c0ec4b3892bc97b) | `kernels` | feat: implement q50 q51 avx2/neon version (#215) | T2, T10 |
| 2024-12-31 | [`0151f893c2ef`](https://github.com/crabml/crabml/commit/0151f893c2ef86192bfb24fc7823779391bf0ea3) | `kernels` | feat: implement vec_dot_q8_k_q8_k_{neon,avx2} (#213) | T2, T10 |
| 2024-12-29 | [`404981de322d`](https://github.com/crabml/crabml/commit/404981de322d9c108aaa0d4983998b2318a8ad7b) | `build` | ci: add linux-avx2, windows{native, avx2}, macos test jobs (#210) | T10 |
| 2024-12-28 | [`a9db7974fc7e`](https://github.com/crabml/crabml/commit/a9db7974fc7e99686cbca1054003f54645f0ea3c) | `kernels` | fix: intel avx2 (#208) | T10 |
| 2024-12-28 | [`a8615ea2abcf`](https://github.com/crabml/crabml/commit/a8615ea2abcf25b0923c54df79dd5d9a119d5b81) | `kernels` | feat: add Q4_0 avx2 version (#209) | T10 |
| 2024-08-07 | [`ae564f6e9dc3`](https://github.com/crabml/crabml/commit/ae564f6e9dc31caf69314f5cbcf0595f1c3eea52) | `hardware-backends` | feat(vulkan): pass test with vulkan (#200) | T15 |
| 2024-06-16 | [`d5aa9a237b6d`](https://github.com/crabml/crabml/commit/d5aa9a237b6dc7a7109a71a1d7df85072b9e7c96) | `hardware-backends` | feat(vulkan): add shaders for matmul and batch_matmul (#199) | T15 |
| 2024-06-16 | [`a83d61c46c50`](https://github.com/crabml/crabml/commit/a83d61c46c50b194840b5a0354a4d7630ebb9192) | `hardware-backends` | feat(vulkan): add concatenate shader (#198) | T15 |
| 2024-06-15 | [`b1c773396347`](https://github.com/crabml/crabml/commit/b1c77339634774a7f66b643aef8cc46ef58eb950) | `hardware-backends` | feat: add more vulkan shaders (dup, contiguous, copy_rows_from) (#197) | T15 |
| 2024-06-15 | [`87063bb5f09a`](https://github.com/crabml/crabml/commit/87063bb5f09ab03090a02c8ffae54672396cd1b9) | `hardware-backends` | feat: add more shaders in vulkan tensor (#196) | T15 |
| 2024-05-19 | [`76febc18e908`](https://github.com/crabml/crabml/commit/76febc18e9087aac44264b9d9efe4c1685bbad97) | `hardware-backends` | feat(vulkan): add arithmetic shader (#193) | T15 |
| 2024-05-18 | [`194609e88b10`](https://github.com/crabml/crabml/commit/194609e88b107b37220bf439031737a906877fac) | `hardware-backends` | feat: add boilerplate for VulkanDevice and VulkanTensor (#184) | T15 |
| 2024-04-15 | [`dabe42fcef86`](https://github.com/crabml/crabml/commit/dabe42fcef864601ed48ad345e0069db45c6faf5) | `kernels` | fix: q4_1 avx2 simd (#168) | T10 |
| 2024-04-11 | [`baada0bdbb3a`](https://github.com/crabml/crabml/commit/baada0bdbb3a283fbff0d3a841f62948460c937b) | `kernels` | optimize(quants): simd optimization on neon over q4_1 (#165) | T2 |
| 2024-04-11 | [`41d91ed0c6f3`](https://github.com/crabml/crabml/commit/41d91ed0c6f30c981b3f2b39185b2cb9da04cc9b) | `quantization` | refactor: simplify q8_1 quantization (#166) | T1 |
| 2024-04-09 | [`62ea10baf23a`](https://github.com/crabml/crabml/commit/62ea10baf23a81d0771077977e066860ab2bf4fb) | `kernels` | optimize(quants): simd optimization on neon over q4_0 (#164) | T2, T3, T11 |
| 2024-04-07 | [`901f380db4ab`](https://github.com/crabml/crabml/commit/901f380db4abbcea416407bf962d27805b49c256) | `attention` | feat: Support mistral (#155) | T3, T8 |
| 2024-04-06 | [`57b0fd1eb1d3`](https://github.com/crabml/crabml/commit/57b0fd1eb1d3be7d26b285d1f2c1769b355bd72e) | `kv-cache` | feat: Add chat support (#150) | T13 |
| 2024-04-03 | [`6959a8acaf53`](https://github.com/crabml/crabml/commit/6959a8acaf533a2097f4ace1332a4d234c91634f) | `kernels` | refactor: use stdsimd on quantize (#152) | T1 |
| 2024-03-31 | [`1cd4f227f5cb`](https://github.com/crabml/crabml/commit/1cd4f227f5cb1cf460b6901f5a6590e17029fe88) | `cpu-overhead` | optimize: use a vanilla thread pool (#146) | T4 |
| 2024-03-29 | [`1752007e4fe6`](https://github.com/crabml/crabml/commit/1752007e4fe662f8eb1f62765df61d5a2a87b270) | `kernels` | optimize: prepare to add batch; use 16 as matmul_vec tile (#145) | T4, T9 |
| 2024-03-24 | [`e6e3c196fd42`](https://github.com/crabml/crabml/commit/e6e3c196fd422574816869a6ee077e38841c4b42) | `kernels` | optimize: add simd on batch_matmul back (#142) | T7 |
| 2024-03-24 | [`daa290e3ee17`](https://github.com/crabml/crabml/commit/daa290e3ee179d59756973fc0d2c0a647e2000f2) | `tooling` | dump metrics for the prefilling phase (#144) | T16 |
| 2024-03-24 | [`c52c2ba12a5c`](https://github.com/crabml/crabml/commit/c52c2ba12a5c5c24199883c1c975b624fb5c704b) | `batching-scheduling` | feat: add batch dimension into llama2 model (#139) | T9 |
| 2024-03-24 | [`8d22a2903734`](https://github.com/crabml/crabml/commit/8d22a2903734d605a18a4376aedad2c36befcf3b) | `quantization` | feat: support q5_k  (#140) | T12 |
| 2024-03-24 | [`698a9f348968`](https://github.com/crabml/crabml/commit/698a9f3489683e00d6b4365fdb626d1e1ec96345) | `kernels` | optimize: concatenate with vectorized f32 to f16 conversion (#143) | T6 |
| 2024-03-23 | [`d70946a4877b`](https://github.com/crabml/crabml/commit/d70946a4877bdbc154f514df12eecb2fcc4bc22e) | `batching-scheduling` | feat: make all the cpu primitives support batch dimension (#136) | T9 |
| 2024-03-23 | [`b91da6c44d5a`](https://github.com/crabml/crabml/commit/b91da6c44d5aa82b9abd4420b2f43618757ca41e) | `kernels` | fix mamtul (#138) | T4 |
| 2024-03-22 | [`f2ed42861480`](https://github.com/crabml/crabml/commit/f2ed4286148041c9f9bac233758770fdf9cf061b) | `memory` | refactor: optimize f16 buf alloc with unsafe set_len (#133) | T5 |
| 2024-03-21 | [`1e622975d56c`](https://github.com/crabml/crabml/commit/1e622975d56c7d15dc1c627ee3cb884de0dce953) | `batching-scheduling` | refactor: seperate prefill and generation (#131) | T9 |
| 2024-03-18 | [`f6f470d632bf`](https://github.com/crabml/crabml/commit/f6f470d632bffe2f5ddf5e9c7612220fb6acfaaf) | `kernels` | fix: fix q8_0 for x96_64 and avx2 (#130) | T10 |
| 2024-03-18 | [`e97e0cc8e429`](https://github.com/crabml/crabml/commit/e97e0cc8e429d7ea58017bf58d1a0ed65a49ac1b) | `kernels` | opimize: optimize q8_0 with x86_64 and avx2 (#118) | T10 |
| 2024-03-18 | [`c9f7149706b7`](https://github.com/crabml/crabml/commit/c9f7149706b78ae19065f2d754fe386e6998b36d) | `quantization` | Feat: support q3_k (#105) | T12 |
| 2024-03-18 | [`bed263a1c09b`](https://github.com/crabml/crabml/commit/bed263a1c09b495bca17334aaa2f3540f610233a) | `memory` | optimize: allocating f16 kv cache (#126) | T5 |
| 2024-03-17 | [`478832d2cdae`](https://github.com/crabml/crabml/commit/478832d2cdaed8b02ea053f5e235af8d23ec2abe) | `kv-cache` | optimize: concatenate f32 to f16 kv cache (#122) | T6 |
| 2024-03-17 | [`322bb684aefe`](https://github.com/crabml/crabml/commit/322bb684aefec6243a739c14b3af16a362995d7c) | `kernels` | optimize: use a fma on column major gemv (#124) | T7 |
| 2024-03-16 | [`347327056176`](https://github.com/crabml/crabml/commit/3473270561762a6669d25e769ce7cd724cbf651d) | `kv-cache` | refactor: add concatenate primitive to tensor; make a better kv cache layout (#121) | T5 |
| 2024-03-14 | [`be632266dad2`](https://github.com/crabml/crabml/commit/be632266dad2c270cc28a6d24798badcc5345fac) | `quantization` | feat: support Q4K (#117) | T12 |
| 2024-03-12 | [`e2b2b9edc669`](https://github.com/crabml/crabml/commit/e2b2b9edc6696469528f4960804366238ea832ba) | `kernels` | Fix: fix q2k dot product (#102) | T12 |
| 2024-03-12 | [`3cfc534b58b2`](https://github.com/crabml/crabml/commit/3cfc534b58b25f2ae52da13bdf9a5d70e5b8dd3b) | `attention` | optimize: do not repeat tensor before adding to kv cache (#103) | T8 |
| 2024-03-12 | [`29f55f054087`](https://github.com/crabml/crabml/commit/29f55f054087617ab8f74af95cfcf269e446071b) | `hardware-backends` | featrue: Expose wgpu support in crabml CLI (#104) | T14 |
| 2024-03-12 | [`14d2075c9752`](https://github.com/crabml/crabml/commit/14d2075c97520e690292c9b4dcb92ad32f084807) | `quantization` | feat: add support for Q6k (#98) | T12 |
| 2024-03-11 | [`7e0170e4a96e`](https://github.com/crabml/crabml/commit/7e0170e4a96e63c52968ef5ae0be688f55f25f44) | `quantization` | Feat: support k-quants q2_k (#93) | T12 |
| 2024-03-10 | [`74787923522c`](https://github.com/crabml/crabml/commit/74787923522c42428ef75b048b3bdb871337128f) | `quantization` | feat: support Q5_0 (#96) | T12 |
| 2024-03-10 | [`7379458930a1`](https://github.com/crabml/crabml/commit/7379458930a1e107a5d4b02c7d332616d474aa3d) | `quantization` | feat: support Q8_K (#90) | T1, T12 |
| 2024-03-10 | [`1585b3760d83`](https://github.com/crabml/crabml/commit/1585b3760d83f0447665ddff2d09eb0969d99707) | `kernels` | chore: add contiguous to tensor (#95) | T16 |
| 2024-03-09 | [`db54456b5fe4`](https://github.com/crabml/crabml/commit/db54456b5fe41230af1b7188ab477a0851be3766) | `memory` | feat: add f16 buf (#87) | T6 |
| 2024-03-09 | [`b2e7cd131c6b`](https://github.com/crabml/crabml/commit/b2e7cd131c6b5c7245048af65e21d88406b5cfa7) | `sampling-output` | optimize: sampling and printing (#85) | T3, T11 |
| 2024-03-09 | [`79bedbf8f6eb`](https://github.com/crabml/crabml/commit/79bedbf8f6eb7f49d42523f4aa2c17c38026efa3) | `kv-cache` | feat: f16 kv cache (#88) | T6 |
| 2024-03-09 | [`249a72595e37`](https://github.com/crabml/crabml/commit/249a72595e37f1c776502a2fc32aae2add2a0716) | `quantization` | feat: support Q5_1 (#89) | T12 |
| 2024-03-06 | [`6cb68ef52054`](https://github.com/crabml/crabml/commit/6cb68ef5205431a16b3484be2254c76fdba14b46) | `tooling` | metric support add walltime (#74) | T16 |
| 2024-03-05 | [`602edb368bd9`](https://github.com/crabml/crabml/commit/602edb368bd945e5ab3a6f38d938f1a659f5b4df) | `memory` | feat: support GEMMA model (#57) | T3 |
| 2024-03-04 | [`205e519a95fc`](https://github.com/crabml/crabml/commit/205e519a95fc9f5e00f2b82921b75583751dc6c3) | `quantization` | refactor: specify the rhs type for vec_dot (#69) | T1 |
| 2024-03-03 | [`aefca2ed7d00`](https://github.com/crabml/crabml/commit/aefca2ed7d0070d8038f2b8948cb1196eca04b81) | `quantization` | feat: Support Q4_0 (#63) | T12 |
| 2024-03-03 | [`071dea4b50b5`](https://github.com/crabml/crabml/commit/071dea4b50b5fffe41a8c29bf681ae2a94ee01dc) | `quantization` | feat: support Q4_1 (#65) | T12 |
| 2024-03-02 | [`5c422badf34a`](https://github.com/crabml/crabml/commit/5c422badf34a2681c96847fc1c099c5b2fefe5a6) | `quantization` | feat: Support Q8_1 (#58) | T1 |
| 2024-03-01 | [`416b93bda91e`](https://github.com/crabml/crabml/commit/416b93bda91ea94b328fc4622d52cdff4ada5d40) | `kernels` | feat: Make Q8_0 works on x86_64 (#42) | T10 |
| 2024-03-01 | [`1a1c989f124d`](https://github.com/crabml/crabml/commit/1a1c989f124d70577f0680408987f70b0199665e) | `kernels` | refactor: Split arch related code into seperate files (#43) | T10 |
| 2024-02-29 | [`2d46b237ca7a`](https://github.com/crabml/crabml/commit/2d46b237ca7aec7f3d9c1a55edb65f8132f8d13e) | `kernels` | feat: Add x86-64 AVX2 support (#41) | T10 |
| 2024-02-25 | [`1c7f2b940cd8`](https://github.com/crabml/crabml/commit/1c7f2b940cd89135e1c0f4c6be630242e9f08c8a) | `kernels` | optimize: softmax, silu, rope (#31) | T11 |
| 2024-02-17 | [`bee56097b625`](https://github.com/crabml/crabml/commit/bee56097b6256d532ddef016aa22610b67ccf3be) | `kernels` | optimize: 13tok/s on 3b q8_0 llama now; add metrics (#30) | T2, T16 |
| 2024-02-16 | [`d100fde25e10`](https://github.com/crabml/crabml/commit/d100fde25e1031d71e76fe7738253f44048c02a2) | `kernels` | optimize: q8_0 dot vec (#29) | T2 |
| 2024-02-06 | [`bbc782e820c9`](https://github.com/crabml/crabml/commit/bbc782e820c930437c573f4fcec160cb08604667) | `quantization` | refactor: quant (#28) | T1 |
| 2024-01-21 | [`0cbf2b9d9dcb`](https://github.com/crabml/crabml/commit/0cbf2b9d9dcbbf66d45d298c3f64be098f9e8ca6) | `hardware-backends` | feat: vectorized GEMV in GPU (#26) | T14 |
| 2024-01-21 | [`0737ac7097f7`](https://github.com/crabml/crabml/commit/0737ac7097f7de20d0702e674381cb5ba9f9a54d) | `quantization` | refactor: unify dequantize (#27) | T1 |
| 2023-12-31 | [`eed92d16de70`](https://github.com/crabml/crabml/commit/eed92d16de70d41781005c14e41370b541c2e76c) | `kernels` | chore: tune matmul (#23) | T14 |
| 2023-12-31 | [`61912865f4ed`](https://github.com/crabml/crabml/commit/61912865f4ed0e2656187a1f41ec048e09bcba7a) | `attention` | refactor: remove repeats in attention (#24) | T8 |
| 2023-12-09 | [`a428bd55b68c`](https://github.com/crabml/crabml/commit/a428bd55b68ca21943022ab24a9adab8cdf1c573) | `hardware-backends` | feat: complete the basic wgpu support (#22) | T14 |
| 2023-12-03 | [`d2a079c78b6d`](https://github.com/crabml/crabml/commit/d2a079c78b6d7305f3ab3ec7169e442bef5c8f5a) | `hardware-backends` | feat: add matmul, rope, extend to wgpu tensor (#21) | T14 |
| 2023-11-12 | [`f04b06f30788`](https://github.com/crabml/crabml/commit/f04b06f307884e8910277b6bb0e803ed6744fa18) | `hardware-backends` | feat: draft wgpu support (#18) | T14 |
| 2023-11-03 | [`2111c3e781a5`](https://github.com/crabml/crabml/commit/2111c3e781a56db5d30f39190d12c58f5130214c) | `graphs-compilation` | Revert "refactor: Add tensor compute graph (#13)" (#14) | — |
| 2023-10-29 | [`7bc47a146b11`](https://github.com/crabml/crabml/commit/7bc47a146b1104e9b322883fa7645d225335debd) | `graphs-compilation` | refactor: Add tensor compute graph (#13) | — |
| 2023-10-29 | [`4e7c360a7af2`](https://github.com/crabml/crabml/commit/4e7c360a7af2b21b00db4cb77c9241534d9d89f6) | `graphs-compilation` | refactor: use a simply trait to replace the op code machine (#11) | — |
| 2023-10-29 | [`13c73b586750`](https://github.com/crabml/crabml/commit/13c73b586750bdc887caa7e6afd7988cd35587c5) | `graphs-compilation` | Revert "refactor: use a simply trait to replace the op code machine (#11)" (#12) | — |
| 2023-10-16 | [`a3ba4c9e9a46`](https://github.com/crabml/crabml/commit/a3ba4c9e9a46634031daa475af436ed3d90ea252) | `kernels` | use dot product with f16 (#10) | — |
| 2023-10-09 | [`8ce631861815`](https://github.com/crabml/crabml/commit/8ce631861815e5b0bbf448016508eab7da162f60) | `kernels` | feat: vectorize matmul (#7) | T2 |
| 2023-10-07 | [`504870fe99a4`](https://github.com/crabml/crabml/commit/504870fe99a4f5f4f7506179112895192ff3f79e) | `quantization` | feat: add a dog slow q8_0 quantization (#6) | T3 |
| 2023-10-06 | [`54fa10e2f4e6`](https://github.com/crabml/crabml/commit/54fa10e2f4e6ea461fab555ed8cbfa3e6b5ae103) | `attention` | refactor mqa with repeat & transpose (#3) | T8 |
| 2023-10-05 | [`98bbea512d0d`](https://github.com/crabml/crabml/commit/98bbea512d0d131c526a65e326522a08537e751d) | `tooling` | add benchmark on matmul; add repeat (#2) | T4 |
| 2023-09-26 | [`32f87dc23cc4`](https://github.com/crabml/crabml/commit/32f87dc23cc4b90af51879034d8b5d7c86030445) | `graphs-compilation` | add a physical tensor id allocation | — |
| 2023-09-16 | [`086626114ec2`](https://github.com/crabml/crabml/commit/086626114ec276e718d2335b45a8afb797966c88) | `loading-startup` | add memmapped loader | T3 |
