# Cactus: optymalizacje inference w historii commitów

| | |
| --- | --- |
| Repozytorium | [cactus-compute/cactus](https://github.com/cactus-compute/cactus) |
| Kategoria w katalogu | Urządzenia mobilne i embedded |
| Przeanalizowany HEAD | [`f16bf49d9692`](https://github.com/cactus-compute/cactus/commit/f16bf49d96925a636cfc296c6512a4cc7f08836f) z 2026-11-29 |
| Historia | 2026-02-23 – 2026-11-29: 370 commitów w historii głównej (first-parent) |
| Przegląd | 344 przejrzane po opisie, 26 pominiętych automatycznie (tylko docs, CI albo testy), 37 związanych z wydajnością, 30 przeczytanych w całości |
| Data analizy | 2026-12-10 |

## Najważniejsze wnioski

- W tej historii Cactus optymalizuje głównie model, a nie kernele. Needle 3 ma 29–121M parametrów, plik 8–29 MB i silnik poniżej 1 MB. Główne mechanizmy to kwantyzacja CQ do 2,125 bita na wagę ([T1. Kwantyzacja CQ: obrót Hadamarda, norma grupy i codebook Lloyd-Max](#t1-kwantyzacja-cq-obrót-hadamarda-norma-grupy-i-codebook-lloyd-max)), trening z numeryką silnika ([T2. QAT dopasowane do numeryki silnika: wagi CQ, aktywacje i KV w 8 bitach](#t2-qat-dopasowane-do-numeryki-silnika-wagi-cq-aktywacje-i-kv-w-8-bitach)), zagnieżdżone podsieci po głębokości ([T4. Zagnieżdżone podsieci: ladder po głębokości i Matryoshka po szerokości](#t4-zagnieżdżone-podsieci-ladder-po-głębokości-i-matryoshka-po-szerokości)), pamięć n-gramowa czytana gatherem ([T5. Engram: pamięć n-gramowa czytana gatherem zamiast mnożenia macierzy](#t5-engram-pamięć-n-gramowa-czytana-gatherem-zamiast-mnożenia-macierzy)), MLP z iloczynów Kroneckera zamiast FFN ([T6. Monarch Hadamard MLP zamiast gęstej FFN](#t6-monarch-hadamard-mlp-zamiast-gęstej-ffn)) i okno KV wyliczane z budżetu 11,5 MiB ([T7. Okno KV liczone ze stałego budżetu bajtów: warstwy lokalne, globalne i GQA z int8](#t7-okno-kv-liczone-ze-stałego-budżetu-bajtów-warstwy-lokalne-globalne-i-gqa-z-int8)). Grafika `assets/model.svg` z wydania Needle 3 podaje „Up to 4k tokens/s decode and 10k tokens/s prefill on a Raspberry Pi 5”, bez rozmiaru modelu i metody pomiaru.
- Plik `.cact` jest projektowany pod `mmap` bez parsowania. Wagi są pre-transposed i ułożone warstwa po warstwie, a nagłówek niesie geometrię oraz numerykę KV, z którą model był trenowany ([T3. Format .cact czytany w miejscu: mmap bez parsowania, wagi pre-transposed i layer-major](#t3-format-cact-czytany-w-miejscu-mmap-bez-parsowania-wagi-pre-transposed-i-layer-major)).
- Runtime MLX dla Nemotron-H (PR #191) liczy iloczyn wprost na kodach CQ. Aktywacja jest obracana transformatą Hadamarda raz na wejście, a wagi nigdy nie są rozpakowywane do pełnej macierzy ([T8. GEMV na wagach CQ bez dekwantyzacji: aktywacja obracana raz, wagi zostają kodami](#t8-gemv-na-wagach-cq-bez-dekwantyzacji-aktywacja-obracana-raz-wagi-zostają-kodami)). Ta zasada odpowiada karcie O07 unpolar, czyli iloczynom int8 zamiast dekwantyzacji i SGEMM.
- Speculative decoding z głowicą MTP na hybrydzie Mamba rozwiązuje cofanie stanu rekurencyjnego zapisem stanu przed blokiem i ponownym skanem przyjętego prefiksu ([T9. MTP z weryfikacją: drafty z głowicy MTP i dokładne cofanie stanu Mamba](#t9-mtp-z-weryfikacją-drafty-z-głowicy-mtp-i-dokładne-cofanie-stanu-mamba)). To wzór dla każdego silnika z warstwami rekurencyjnymi, choć unpolar nic nie generuje.
- Twarde pomiary w historii dotyczą małych zmian po stronie hosta. Logity tylko dla ostatniej pozycji promptu skracają izolowaną pracę 2,48–2,76 raza ([T10. Prefill bez logitów dla pozycji pośrednich: lm_head raz, na ostatniej pozycji](#t10-prefill-bez-logitów-dla-pozycji-pośrednich-lm_head-raz-na-ostatniej-pozycji)). Fused resize obrazu skraca czas z 277,7 do 5,8 ms ([T14. Resize i normalizacja obrazu w jednym kernelu Metal](#t14-resize-i-normalizacja-obrazu-w-jednym-kernelu-metal)). Reużycie modelu między wywołaniami skraca dziesięć ekstrakcji z 1,7 do 0,6 s ([T15. Model i rozwiązane wagi trzymane między wywołaniami zamiast budowania ich przy każdym żądaniu](#t15-model-i-rozwiązane-wagi-trzymane-między-wywołaniami-zamiast-budowania-ich-przy-każdym-żądaniu)).
- Kod natywnego silnika C++ nie jest w tej historii. Dwie zmiany najciekawsze dla iPhone'a znamy tylko z opisów commitów „Pin engine”: stan prefiksu przywracany przy reset ([T16. Stan prefiksu (fakty systemowe i narzędzia) przywracany przy reset zamiast liczenia od nowa](#t16-stan-prefiksu-fakty-systemowe-i-narzędzia-przywracany-przy-reset-zamiast-liczenia-od-nowa)) i wybór kernela dotprod w czasie działania ([T17. Wybór kernela dotprod w czasie działania w jednej binarce silnika](#t17-wybór-kernela-dotprod-w-czasie-działania-w-jednej-binarce-silnika)).

## Architektura w skrócie

Repozytorium w HEAD to pakiet Pythona `cactus-compute` z trzema warstwami.

1. **Agent API** (`cactus/agent/`). `cactus.Cactus` (alias `Needle`) robi tool calling i ekstrakcję, `Whistle` rozpoznaje mowę, a `Mirage` opisuje obrazy. Wywołania idą przez `ctypes` do natywnej biblioteki `libcactus` (`cactus/agent/runtime.py`). Biblioteka jest pobierana z Hugging Face (`Cactus-Compute/cactus`) w wersji przypiętej commitem i SHA-256 (`cactus/agent/fetch.py`). Lista `PLATFORMS` ma 17 celów, między innymi `ios-arm64`, `android-arm64`, `linux-armv7`, `watchos-arm64` i `wasm`. Silnik mapuje wagi `.cact` i, jak mówią docs, „cannot unload weights”. Dlatego modele dostrojone działają w osobnym procesie workera (`cactus/_worker.py`).
2. **Model i eksport** (`cactus/model/`). Ta warstwa obejmuje trening i fine-tuning LoRA w JAX, QAT, eksport `.cact` (`export.py`) i architekturę Needle (`architecture.py`). Model to „Simple Attention Network”: attention GQA z przyczynową konwolucją na Q, K i V, warstwy lokalne (okno 1024) i globalne, Hadamard MLP, engram, cztery tory residual „mHC” mieszane algorytmem Sinkhorna oraz głowice probe dla confidence, routera i embeddingu. Docstring eksportu mówi o „C++ / single-mega-kernel inference”, ale kodu tego silnika w repozytorium nie ma; trafia do użytkownika jako binarka.
3. **Runtime MLX** (`cactus/mlx/`, od 2026-11-11). To osobna ścieżka dla dużych checkpointów Nemotron-H w formacie CQ (przykład z README: `nemotron-3.5-120b-cq`) na Apple silicon. Hot path tworzą kernele Metal dla iloczynów na kodach CQ, gather embeddingu, MTP z weryfikacją i skompilowany graf dekodowania.

Historia `main` zaczyna się 2026-02-23 od kodu badawczego Needle (JAX na TPU). Od 2026-05-15 do 2026-08-09 w `main` nie ma commitów. 2026-08-10 jeden commit ([`43f10729d818`](https://github.com/cactus-compute/cactus/commit/43f10729d818f3ae3cf3de5b2d7e422385877507)) wnosi gotowe Needle 2 z CQ, `.cact`, Hadamard MLP i engramem. Według README dawny ogólny SDK to `cactus-engine` (PyPI), a Needle 2 zostało na gałęzi `legacy`.

## Przydatność dla unpolar

| Technika | Ocena | Dlaczego |
| --- | --- | --- |
| [T1. Kwantyzacja CQ: obrót Hadamarda, norma grupy i codebook Lloyd-Max](#t1-kwantyzacja-cq-obrót-hadamarda-norma-grupy-i-codebook-lloyd-max) | brak | Wagi 2–4-bitowe łamią regułę tylko Q8_0 (MODEL-04), a mapowane wagi to tylko 1,0 MB z 121,8 MB ledgera iOS, więc mniejszy plik nie zmniejsza szczytu pamięci. |
| [T2. QAT dopasowane do numeryki silnika: wagi CQ, aktywacje i KV w 8 bitach](#t2-qat-dopasowane-do-numeryki-silnika-wagi-cq-aktywacje-i-kv-w-8-bitach) | brak | To trening; unpolar do czerwca 2027 tylko uruchamia model (A55) i dopuszcza jako pochodne wyłącznie trymowanie słownika i destylację. |
| [T3. Format .cact czytany w miejscu: mmap bez parsowania, wagi pre-transposed i layer-major](#t3-format-cact-czytany-w-miejscu-mmap-bez-parsowania-wagi-pre-transposed-i-layer-major) | brak | Llama.cpp już mapuje GGUF z wyrównanymi danymi tensorów (1,0 MB „mapped weights” w ledgerze), więc nie ma tu parsowania ani kopii do usunięcia. |
| [T4. Zagnieżdżone podsieci: ladder po głębokości i Matryoshka po szerokości](#t4-zagnieżdżone-podsieci-ladder-po-głębokości-i-matryoshka-po-szerokości) | brak | Rung to model z wyciętymi warstwami, a qwen35 nie był trenowany z ladder; odczyty nie zmieszczą się w 0,01 od modelu referencyjnego (MODEL-05). |
| [T5. Engram: pamięć n-gramowa czytana gatherem zamiast mnożenia macierzy](#t5-engram-pamięć-n-gramowa-czytana-gatherem-zamiast-mnożenia-macierzy) | brak | Zmiana architektury, a unpolar uruchamia tylko modele basal o tej samej architekturze (REQ-BASAL-MODELS). |
| [T6. Monarch Hadamard MLP zamiast gęstej FFN](#t6-monarch-hadamard-mlp-zamiast-gęstej-ffn) | brak | Zmiana architektury jak w T5; qwen35 ma gęstą FFN wytrenowaną w basal. |
| [T7. Okno KV liczone ze stałego budżetu bajtów: warstwy lokalne, globalne i GQA z int8](#t7-okno-kv-liczone-ze-stałego-budżetu-bajtów-warstwy-lokalne-globalne-i-gqa-z-int8) | częściowa | Metoda liczenia pamięci na pozycję pasuje do doboru n_ctx i n_ubatch pod 130 MB (karta O10), a KV w 8 bitach dałby ok. 6 MB z 12,6 MB; okno przesuwne wymaga modelu trenowanego z nim. |
| [T8. GEMV na wagach CQ bez dekwantyzacji: aktywacja obracana raz, wagi zostają kodami](#t8-gemv-na-wagach-cq-bez-dekwantyzacji-aktywacja-obracana-raz-wagi-zostają-kodami) | częściowa | Ta sama zasada co karta O07: liczyć na skwantyzowanych wagach zamiast rozpakowywać je do F32, co usuwa 26,9 MB scratchu Accelerate; kod Metal i 1–4-bitowe kody CQ się nie przenoszą. |
| [T9. MTP z weryfikacją: drafty z głowicy MTP i dokładne cofanie stanu Mamba](#t9-mtp-z-weryfikacją-drafty-z-głowicy-mtp-i-dokładne-cofanie-stanu-mamba) | brak | Unpolar nic nie generuje: jeden forward po prompcie i softmax po kodach opcji. |
| [T10. Prefill bez logitów dla pozycji pośrednich: lm_head raz, na ostatniej pozycji](#t10-prefill-bez-logitów-dla-pozycji-pośrednich-lm_head-raz-na-ostatniej-pozycji) | częściowa | Llama.cpp już liczy LM head tylko dla tokenów z logitami; zysk zostaje tylko, jeśli BasalRuntime prosi o logity dla całego promptu, a rezerwację bufora logitów rozwiązuje n_outputs_max. |
| [T11. Dekodowanie w skompilowanych segmentach: warstwy Mamba i MoE w mx.compile, attention poza grafem](#t11-dekodowanie-w-skompilowanych-segmentach-warstwy-mamba-i-moe-w-mxcompile-attention-poza-grafem) | brak | Kompilacja dotyczy dekodowania w MLX, a unpolar nie dekoduje i nie używa MLX. |
| [T12. MoE w dwóch wywołaniach kernela: GEMV po indeksach ekspertów z ReLU do kwadratu w epilogu](#t12-moe-w-dwóch-wywołaniach-kernela-gemv-po-indeksach-ekspertów-z-relu-do-kwadratu-w-epilogu) | brak | qwen35 nie ma ekspertów MoE, a kernel jest tylko dla Metal. |
| [T13. Embedding jako gather z mapowanego pliku: na GPU trafiają tylko wiersze żądanych tokenów](#t13-embedding-jako-gather-z-mapowanego-pliku-na-gpu-trafiają-tylko-wiersze-żądanych-tokenów) | brak | Llama.cpp na CPU czyta z zmapowanego `token_embd` tylko potrzebne wiersze (get_rows). |
| [T14. Resize i normalizacja obrazu w jednym kernelu Metal](#t14-resize-i-normalizacja-obrazu-w-jednym-kernelu-metal) | brak | Unpolar nie przetwarza obrazów. |
| [T15. Model i rozwiązane wagi trzymane między wywołaniami zamiast budowania ich przy każdym żądaniu](#t15-model-i-rozwiązane-wagi-trzymane-między-wywołaniami-zamiast-budowania-ich-przy-każdym-żądaniu) | częściowa | Rozgrzany proces jest o ok. 14% szybszy od świeżego (M27i); lekcja dla BasalRuntime to trzymać model i kontekst między elementami i nie sprawdzać pliku modelu przy każdym żądaniu (karta O13). |
| [T16. Stan prefiksu (fakty systemowe i narzędzia) przywracany przy reset zamiast liczenia od nowa](#t16-stan-prefiksu-fakty-systemowe-i-narzędzia-przywracany-przy-reset-zamiast-liczenia-od-nowa) | częściowa | Szablon i system to 37 tokenów wspólnych dla każdego elementu, ale kopia stanu po prefiksie wymaga dodatkowej sekwencji ze stanem rekurencyjnym (40,4 MB w ledgerze przy dwóch sekwencjach); na iOS brakuje marginesu. |
| [T17. Wybór kernela dotprod w czasie działania w jednej binarce silnika](#t17-wybór-kernela-dotprod-w-czasie-działania-w-jednej-binarce-silnika) | częściowa | Rozwiązuje problem karty O06 (slice iOS z GGML_NATIVE=OFF, bez dotprod i i8mm), ale Cactus pokazuje tylko nazwę zmiany; wzór kodu jest w raporcie MNN, a zysk daje dopiero ścieżka int8 (O07). |
| [T18. Transkrypcja strumieniowa: ponowny przebieg po ogonie i zatwierdzanie słów zgodnych w dwóch przebiegach](#t18-transkrypcja-strumieniowa-ponowny-przebieg-po-ogonie-i-zatwierdzanie-słów-zgodnych-w-dwóch-przebiegach) | brak | Unpolar nie przetwarza mowy ani strumieni. |

## Oś czasu optymalizacji

- **2026-02-23 – 2026-03-06: badania nad małym modelem w JAX.** Powstają GQA ([`2deb4f58e55d`](https://github.com/cactus-compute/cactus/commit/2deb4f58e55dc373aacd93b1f523123e8b8db210)), własny słownik SentencePiece 8192 ([`a9334eeaebc4`](https://github.com/cactus-compute/cactus/commit/a9334eeaebc4923b06ae3f96e92094f0fcd6e01e)) i QAT INT4 ([`1fa0059cab2f`](https://github.com/cactus-compute/cactus/commit/1fa0059cab2f5d04b8aca7de70d1fb09273f32d0)). Pruning warstw i bloków oraz sparsyfikacja ([`3940814ea1a1`](https://github.com/cactus-compute/cactus/commit/3940814ea1a1e58a10737009e5eb27d03bcbb657), [`6d896e1ac693`](https://github.com/cactus-compute/cactus/commit/6d896e1ac69316999f14b0737a48b0acb983870d), [`7ccad3128e45`](https://github.com/cactus-compute/cactus/commit/7ccad3128e45fa45fe97cfb7781379beedacd434)) szybko znikają. Gated DeltaNet pojawia się i jest wycofywany tego samego dnia ([`3c885b482ff0`](https://github.com/cactus-compute/cactus/commit/3c885b482ff049ff8af66f360756f120f99046e5), [`18ac111b92d0`](https://github.com/cactus-compute/cactus/commit/18ac111b92d0cd78bbf5d251a2e529ed8a016151)). Matryoshka przechodzi z cięcia d_model ([`fd873c30dd0c`](https://github.com/cactus-compute/cactus/commit/fd873c30dd0c6084e7fbd92e7994b54b71050bce)) na cięcie wnętrza FFN ([`9fbe8b484dee`](https://github.com/cactus-compute/cactus/commit/9fbe8b484dee3f99ce73765df9fe92e5fb4e8ce8)).
- **2026-03-07 – 2026-05-15: dane, trening i odchudzanie.** FFN zostaje wyłączona domyślnie ([`bc3a3ddf3767`](https://github.com/cactus-compute/cactus/commit/bc3a3ddf37672d462b6a50dae47566ec4322bb37)), dekoder zmniejszony z 16 do 8 warstw ([`6838109115c3`](https://github.com/cactus-compute/cactus/commit/6838109115c35d1ae4769cdd10edcb844aa85727)), a QAT dostaje opcję INT8 ([`cef25b02d0f5`](https://github.com/cactus-compute/cactus/commit/cef25b02d0f54273e7cf24d32a836e49c86a0392)). Większość commitów dotyczy danych do tool callingu.
- **2026-05-15 – 2026-08-09:** brak commitów w `main`.
- **2026-08: Needle 2 i format `.cact`.** [`43f10729d818`](https://github.com/cactus-compute/cactus/commit/43f10729d818f3ae3cf3de5b2d7e422385877507) wnosi CQ, `.cact`, Hadamard MLP, engram, budżet KV i QAT z A8. Trzy dni później geometria trafia do nagłówka ([`d638d1670f28`](https://github.com/cactus-compute/cactus/commit/d638d1670f285fcde504f41d90d8193969332d34)), a pin silnika 2.0.1 dodaje „runtime dotprod dispatch” ([`eb57267f713f`](https://github.com/cactus-compute/cactus/commit/eb57267f713f9bda0638ba92f7602083e85a6b62)).
- **2026-09: Needle 3.** Wchodzą ladder po głębokości, okno lokalne 1024 z warstwami globalnymi, osobne wymiary głów QK i V, A8 dla K, V i Q oraz skale AB wokół kwantyzatora ([`f2710bfcf95f`](https://github.com/cactus-compute/cactus/commit/f2710bfcf95f1ad21d44d239db994ed5279dbc50), [`d06bafb90b88`](https://github.com/cactus-compute/cactus/commit/d06bafb90b88bfe9979c7ff6e981ffc7f2abab22)). Wydanie z CQ2 przy 2,125 bita na wagę to [`d835fb487a1a`](https://github.com/cactus-compute/cactus/commit/d835fb487a1a0ab688b110dbcd2b63b31ea246b9). Silnik 3.0.1 przywraca stan prefiksu przy reset ([`366b43cd8593`](https://github.com/cactus-compute/cactus/commit/366b43cd8593fb520695c1bb89b9c3080762961b)).
- **2026-10: mowa.** Powstaje Whistle ze strumieniową transkrypcją ([`4b28de73c0b7`](https://github.com/cactus-compute/cactus/commit/4b28de73c0b74ce5e2ef0550a1b2de466cc80883)), a QAT dostaje backend MLX z tą samą numeryką ([`ef3cf7543204`](https://github.com/cactus-compute/cactus/commit/ef3cf7543204d99878c0dd913a05f6a506da4be8)).
- **2026-11: cactus-compute 4.x.** Wychodzi Mirage w 2 bitach ([`ee2ffc67fe0f`](https://github.com/cactus-compute/cactus/commit/ee2ffc67fe0f9537d4928e158440c7d228a63100)) i `set_threads` ([`bafcf7348607`](https://github.com/cactus-compute/cactus/commit/bafcf7348607c89f30ff9fde8e59d20b76baa86f)). Runtime MLX dla Nemotron-H CQ przychodzi w [`ae1a8dee4639`](https://github.com/cactus-compute/cactus/commit/ae1a8dee463912d383b49cd319f2a5cdc8690f91) (PR #191), a potem poprawki z pomiarami: fused resize ([`44f8e0ec1ec7`](https://github.com/cactus-compute/cactus/commit/44f8e0ec1ec71dddf028e7c37635cce01b3cdcc5)), prefill MTP ([`74a3e4431b88`](https://github.com/cactus-compute/cactus/commit/74a3e4431b88a0f5f8e0608cb0578d17f3139848)), ścieżka grafu dekodowania ([`02a44ebbcdb8`](https://github.com/cactus-compute/cactus/commit/02a44ebbcdb8e092e236c801b5cbc90891bf8943)) i reużycie modeli ([`f72082a32059`](https://github.com/cactus-compute/cactus/commit/f72082a32059d1590dab24c19c5a0a172afcfc51), [`f3fa4ca89497`](https://github.com/cactus-compute/cactus/commit/f3fa4ca894974d3bd841d810487f254abc671c9e)).

## Techniki

### T1. Kwantyzacja CQ: obrót Hadamarda, norma grupy i codebook Lloyd-Max

![T1: Kwantyzacja CQ: obrót Hadamarda, norma grupy i codebook Lloyd-Max](cactus-compute--cactus/t1.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`43f10729d818`](https://github.com/cactus-compute/cactus/commit/43f10729d818f3ae3cf3de5b2d7e422385877507) wprowadzenie w `main` (W4, mixed-bit, QAT przez szum), [`f2710bfcf95f`](https://github.com/cactus-compute/cactus/commit/f2710bfcf95f1ad21d44d239db994ed5279dbc50) skale AB wokół kwantyzatora, głowy probe w CQ, [`26b69669c393`](https://github.com/cactus-compute/cactus/commit/26b69669c3934815728ff1f1d5aba07dfd1ea5be) jedno W4, usunięte mixed-bit i szum, [`d835fb487a1a`](https://github.com/cactus-compute/cactus/commit/d835fb487a1a0ab688b110dbcd2b63b31ea246b9) Needle 3: CQ2 przy 2,125 bita na wagę, [`ee2ffc67fe0f`](https://github.com/cactus-compute/cactus/commit/ee2ffc67fe0f9537d4928e158440c7d228a63100) Mirage w 2 bitach |
| PR | [#187](https://github.com/cactus-compute/cactus/pull/187) (Mirage) |
| unpolar | **brak**: wagi 2–4-bitowe łamią regułę tylko Q8_0, a plik wag nie jest tym, co ogranicza szczyt pamięci na iOS |

**Problem.** Model ma działać na telefonach, zegarkach i mikrokontrolerach, więc cały plik wag musi mieć kilkadziesiąt MB. W marcu 2026 projekt kwantyzował wagi zwykłym symetrycznym INT4 w grupach po 32, ze skalą z maksimum modułu (T2). Interpretacja: przy 2 bitach taka skala źle znosi wartości odstające, bo jedna duża waga rozciąga siatkę całej grupy.

**Mechanizm.** `cq_quantize` w `cactus/model/quantize.py` dzieli wiersz macierzy na grupy po 128 wartości wzdłuż osi redukcji. Każdą grupę mnoży przez znormalizowaną macierz Walsha-Hadamarda 128 × 128 (`_cq_hadamard_np`). Potem liczy normę L2 grupy i zapisuje ją w FP16. Wektor jednostkowy kwantuje skalarnie: każda współrzędna dostaje indeks najbliższego poziomu codebooka Lloyd-Max. Codebook jest liczony dla rozkładu N(0,1) (`_lloyd_max_gaussian`, 200 iteracji na 400 000 próbek) i dzielony przez √128. Eksport (`_cq_pack` w `export.py`) pakuje indeksy LSB-first po 8, „at bits=4 it is the classic nibble packing”, i dopisuje normy FP16. Codebooki cb2, cb3 i cb4 leżą w nagłówku pliku. Silnik odtwarza grupę jako `(codebook_bits[idx] * norm) @ H`. Format zna też warianty ternary (1,58 bita, poziomy {−c, 0, +c}, c = 1,2240064; „sign-extending each 2-bit field directly produces -1, 0, +1 in the NEON kernel”) i binary (±√(2/π)).

Needle 3 ([`f2710bfcf95f`](https://github.com/cactus-compute/cactus/commit/f2710bfcf95f1ad21d44d239db994ed5279dbc50)) owija kwantyzator uczonymi skalami AB: `leaf -> a * fn(b * leaf)` (`_map_quant_leaves`). Docstring `ab_init_params` mówi, że a i b startują jako 1 albo jako losowe ±1 („randomized-Hadamard init for from-scratch/SFT runs”), z a·b = 1. Refaktor [`26b69669c393`](https://github.com/cactus-compute/cactus/commit/26b69669c3934815728ff1f1d5aba07dfd1ea5be) usunął z pakietu mixed-bit (`cq_mixed_params`, osobne bity per tensor) i QAT przez wstrzykiwanie szumu skalibrowanego do błędu CQ (`add_cq_noise`). Zostało jedno W4 do lokalnego eksportu. README wydania mówi: „Local fine-tuning trains and exports at 4 bits ... The 2-bit post-training and quantisation behind the shipped model ... run on the Cactus Platform”.

**Efekt.** README Needle 3 ([`d835fb487a1a`](https://github.com/cactus-compute/cactus/commit/d835fb487a1a0ab688b110dbcd2b63b31ea246b9)): „The whole model is a single 8-29 MB binary” i „Cactus Quants at 2.125 bits per weight”. Plik `assets/model.svg` z tego commita: „29-121M Laddered Simple Attention Networks, CQ2 quantisation”. 2,125 bita to 2 bity indeksu plus 16 bitów normy na 128 wag. `llms.txt` w HEAD podaje 35 MB dla `needle3.cact`. Commity nie podają błędu kwantyzacji ani porównania CQ z INT4.

**Koszty i ograniczenia.** Dekwantyzacja wymaga odwrotnej transformaty Hadamarda na każdej grupie. Można ją ominąć, obracając aktywację zamiast wag (T8). Codebook jest wspólny dla całego modelu, więc jedyną skalą lokalną jest norma grupy (od Needle 3 także a i b). Jakość przy 2 bitach zależy od post-trainingu, którego kod nie jest publiczny.

**Jak przenieść do innych silników.** Wymaga własnego formatu wag i kernela. Kroki: (1) FWHT na grupach 128 przy eksporcie, (2) norma FP16 na grupę, (3) jeden codebook Lloyd-Max dla rozkładu Gaussa, (4) w kernelu `codebook[idx] * norm`, a potem odwrotna FWHT albo obrót aktywacji. Ma sens dla silników mobilnych i przeglądarkowych z małymi modelami, w których rozmiar pobieranego pliku jest ograniczeniem. Bez QAT albo post-trainingu (T2) 2 bity są ryzykowne.

**Przydatność dla unpolar.** Brak. Reguła MODEL-04 dopuszcza tylko Q8_0, a każda pochodna poniżej Q8_0 jest wykluczona. Argument za zmianą reguły też nie istnieje. Interpretacja: `pico-t` przy 2,125 bita zamiast 8,5 bita Q8_0 zmalałby z 575,6 MB do ok. 144 MB. Limit artefaktu na iOS (600 MB) jest już spełniony, a mapowane wagi to 1,0 MB `phys_footprint`, więc szczytu 130 MB by to nie ruszyło.

### T2. QAT dopasowane do numeryki silnika: wagi CQ, aktywacje i KV w 8 bitach

![T2: QAT dopasowane do numeryki silnika: wagi CQ, aktywacje i KV w 8 bitach](cactus-compute--cactus/t2.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`1fa0059cab2f`](https://github.com/cactus-compute/cactus/commit/1fa0059cab2f5d04b8aca7de70d1fb09273f32d0) wprowadzenie: INT4 w grupach 32 ze STE, [`d3ca772ef4a2`](https://github.com/cactus-compute/cactus/commit/d3ca772ef4a26efce863cc8c261d49d281d5ae46) perplexity walidacji po INT4, [`cef25b02d0f5`](https://github.com/cactus-compute/cactus/commit/cef25b02d0f54273e7cf24d32a836e49c86a0392) opcja INT8, [`43f10729d818`](https://github.com/cactus-compute/cactus/commit/43f10729d818f3ae3cf3de5b2d7e422385877507) CQ ze STE, A8, KV w CQ, [`cd2f97642643`](https://github.com/cactus-compute/cactus/commit/cd2f97642643e70832d8c6f8d9ba998b9c168de9) QAT w fine-tuningu, [`f2710bfcf95f`](https://github.com/cactus-compute/cactus/commit/f2710bfcf95f1ad21d44d239db994ed5279dbc50) A8 per head dla K, V i Q, głowy probe w CQ, [`26b69669c393`](https://github.com/cactus-compute/cactus/commit/26b69669c3934815728ff1f1d5aba07dfd1ea5be) usunięty QAT przez szum, [`ef3cf7543204`](https://github.com/cactus-compute/cactus/commit/ef3cf7543204d99878c0dd913a05f6a506da4be8) ta sama numeryka w backendzie MLX |
| PR | [#149](https://github.com/cactus-compute/cactus/pull/149) (MLX) |
| unpolar | **brak**: to trening, a unpolar do czerwca 2027 tylko uruchamia model |

**Problem.** Model kwantyzowany po treningu traci jakość, a silnik liczy aktywacje i KV cache w 8 bitach. Model, który nigdy nie widział tej numeryki, odpowiada inaczej w silniku niż w treningu.

**Mechanizm.** Wszystkie warianty używają straight-through estimatora (STE): forward liczy na wartościach skwantyzowanych, a gradient przechodzi tak, jakby kwantyzacji nie było (`w + jax.lax.stop_gradient(q - w)`).

1. Marzec 2026 ([`1fa0059cab2f`](https://github.com/cactus-compute/cactus/commit/1fa0059cab2f5d04b8aca7de70d1fb09273f32d0)): `_fake_quantize_int4`, symetryczne INT4 w grupach po 32 wzdłuż osi wejścia, skala = max|w|/7, na każdym jądrze `Dense` w kroku treningu. [`d3ca772ef4a2`](https://github.com/cactus-compute/cactus/commit/d3ca772ef4a26efce863cc8c261d49d281d5ae46) dodaje do raportu epoki „Quant val ppl (INT4 g32)”. [`cef25b02d0f5`](https://github.com/cactus-compute/cactus/commit/cef25b02d0f54273e7cf24d32a836e49c86a0392) dodaje `--precision int8`.
2. Needle 2 i 3 (`cactus/model/quantize.py`): wagi przez `cq_ste` (CQ z T1, 4 bity, grupy 128); aktywacje przez `fake_quant_act`, symetryczne 8 bitów z jedną skalą na wiersz; K i V przez `maybe_quant_kv`, A8 na głowę przy `KV_BITS >= 8`, w przeciwnym razie CQ w grupach 64; Q przez `maybe_quant_query`, „Per-head A8 query quantization matching the native attention kernel”; macierze głowic probe w CQ z `HEAD_BITS = 4` (`head_weight`). `configure_deploy(act_bits=8, kv_bits=8, kv_group=64)` ustawia te szerokości globalnie i czyści cache JAX.
3. Fine-tuning ([`cd2f97642643`](https://github.com/cactus-compute/cactus/commit/cd2f97642643e70832d8c6f8d9ba998b9c168de9)): `--qat-bits auto|none|2|4`; przy QAT `configure_deploy` bierze `act_bits` i `kv_bits` z konfiguracji modelu, więc LoRA uczy się w numeryce wdrożenia.
4. Backend MLX ([`ef3cf7543204`](https://github.com/cactus-compute/cactus/commit/ef3cf7543204d99878c0dd913a05f6a506da4be8)) powtarza „CQ weight quantisation with its straight-through estimator (Hadamard-rotated groups, Lloyd-Max codebook, fp16 norms, left-on-tie nearest level), A8 activation fake-quant, and A8 or CQ KV with A8 queries”.

Do tego dochodzi zasada formatu: `kv_bits` i `kv_window` są zapisane w `.cact`, bo „a model quantized for one must be RUN at it - leaving either to a runtime flag silently serves the wrong numerics” (T3).

**Efekt.** Commity i PR nie podają pomiarów jakości ani szybkości dla QAT. Test MLX notuje, że „Rounding under quant flips on ulp-level differences”, więc zgodność JAX i MLX jest sprawdzana pozycja po pozycji z marginesem na kilka zmian.

**Koszty i ograniczenia.** Forward w treningu jest droższy o kwantyzacje i `jax.lax.cond`. Stan numeryki siedzi w zmiennych globalnych modułu (`configure_deploy`), więc zmiana wymaga wyczyszczenia cache JAX. Na granicach zaokrągleń różne backendy dają różne wyniki, co utrudnia testy zgodności.

**Jak przenieść do innych silników.** Dotyczy projektów, które trenują lub dostrajają własne modele. Kroki: (1) spisać numerykę kerneli silnika (szerokość i granulacja skal dla wag, aktywacji, K, V i Q), (2) wstawić fake-quant w tych samych miejscach forwardu ze STE, (3) zapisać parametry numeryki w pliku modelu, żeby runtime nie mógł ich zmienić. Dla serwerów i GPU najczęściej wystarcza post-training. QAT ma sens, gdy bity spadają do 2–4 albo gdy KV cache jest kwantyzowany.

**Przydatność dla unpolar.** Brak. Do konferencji w czerwcu 2027 unpolar tylko uruchamia model (A55). Dopuszczone pochodne to trymowanie słownika i destylowany student (MODEL-04), a waga musi zostać Q8_0. Gdyby po 2027 powstał destylowany student, zasada „numeryka silnika w pętli treningu” przyda się przy KV w 8 bitach (karta O11).

### T3. Format .cact czytany w miejscu: mmap bez parsowania, wagi pre-transposed i layer-major

![T3: Format .cact czytany w miejscu: mmap bez parsowania, wagi pre-transposed i layer-major](cactus-compute--cactus/t3.svg)

| | |
| --- | --- |
| Kategoria | `loading-startup` |
| Commity | [`43f10729d818`](https://github.com/cactus-compute/cactus/commit/43f10729d818f3ae3cf3de5b2d7e422385877507) wprowadzenie (W4A8, katalog bez nazw, bloby 64 B), [`d638d1670f28`](https://github.com/cactus-compute/cactus/commit/d638d1670f285fcde504f41d90d8193969332d34) geometria w nagłówku, [`f2710bfcf95f`](https://github.com/cactus-compute/cactus/commit/f2710bfcf95f1ad21d44d239db994ed5279dbc50) pola Needle 3: okno lokalne, maska warstw globalnych, tapy konwolucji, głowy w CQ |
| PR | — |
| unpolar | **brak**: llama.cpp już mapuje GGUF w miejscu |

**Problem.** Silnik ma mieć poniżej 1 MB i startować szybko na słabym sprzęcie. Parser formatu z nazwami tensorów, transpozycja i kopiowanie wag przy starcie kosztują kod, czas i pamięć.

**Mechanizm.** Docstring `cactus/model/export.py` definiuje `.cact` jako „the deployment weights the C++ / single-mega-kernel inference reads (mmap or linked read-only section; no parsing)”. Układ:

- nagłówek little-endian z tagiem, liczbą tensorów, długością codebooków, `kv_window` i `kv_bits`; od [`d638d1670f28`](https://github.com/cactus-compute/cactus/commit/d638d1670f285fcde504f41d90d8193969332d34) także z geometrią (wymiary, liczba warstw, układ engramu i mHC, `rope_theta`), a od [`f2710bfcf95f`](https://github.com/cactus-compute/cactus/commit/f2710bfcf95f1ad21d44d239db994ed5279dbc50) z oknem lokalnym, maską warstw globalnych i liczbą tapów konwolucji na Q, K i V;
- codebooki Lloyd-Max w f32;
- katalog tensorów **bez nazw** (dtype, kształt, offset, liczba bajtów, rozmiar grupy, bity); silnik zna stałą kolejność;
- bloby wyrównane do 64 bajtów, „Weights are PRE-TRANSPOSED to [out, in] so each output row is contiguous along the reduction axis (what a GEMV/GEMM stream wants, and the axis quant groups run along). Tensors are LAYER-MAJOR ... so the kernel's working set for one layer is contiguous”;
- na końcu tokenizer SentencePiece jako surowy załącznik, więc model jest jednym plikiem.

W [`43f10729d818`](https://github.com/cactus-compute/cactus/commit/43f10729d818f3ae3cf3de5b2d7e422385877507) geometria była zaszyta w runtime („canon_config in needle_model.cpp”), a nagłówek miał 5 pól. Trzy dni później [`d638d1670f28`](https://github.com/cactus-compute/cactus/commit/d638d1670f285fcde504f41d90d8193969332d34) przeniósł ją do nagłówka: „The runtime reads the geometry from the header, so one binary loads and runs any configuration”. To warunek dla podsieci z T4. W HEAD `_HDR_FMT = "<48If"` daje 49 pól po 4 bajty. Interpretacja: zdanie „fixed 120-byte header” w docstringu jest z wersji z 30 polami.

**Efekt.** Commity nie podają czasu ładowania. README Needle 3: „the file the engine maps and reads in place” i „Every deployment target ships a prebuilt engine under 1 MB that loads the `needle3.cact` weights at start”.

**Koszty i ograniczenia.** Kolejność tensorów jest kontraktem między eksportem a silnikiem: każda zmiana architektury wymaga nowego tagu (0x05E12A82 → 0x05E12A83 w [`d638d1670f28`](https://github.com/cactus-compute/cactus/commit/d638d1670f285fcde504f41d90d8193969332d34), → 0x05E12A84 w [`f2710bfcf95f`](https://github.com/cactus-compute/cactus/commit/f2710bfcf95f1ad21d44d239db994ed5279dbc50)). Bez nazw plik trudniej debugować. Format obsługuje jedną architekturę.

**Jak przenieść do innych silników.** Dla silników embedded i WASM: wagi w kolejności, w jakiej czyta je pętla warstw, wiersze ciągłe wzdłuż osi redukcji, wyrównanie pod SIMD i `mmap`, numeryka w nagłówku. GGUF daje większość tego z nazwami tensorów. Zysk z braku nazw to głównie mniejszy kod parsera.

**Przydatność dla unpolar.** Brak. Llama.cpp mapuje GGUF i wskazuje tensory w głąb mapowania; ledger iOS pokazuje 1,0 MB „mapped weights” przy pliku 575,6 MB ([raport llama.cpp, T5](ggml-org--llama.cpp.md#t5-ładowanie-wag-mmap-formaty-ggjt-i-gguf-direct-io-i-leniwe-odczyty-tensorów)). Zapis numeryki KV w pliku nie dotyczy unpolar, dopóki KV cache nie jest kwantyzowany.

### T4. Zagnieżdżone podsieci: ladder po głębokości i Matryoshka po szerokości

![T4: Zagnieżdżone podsieci: ladder po głębokości i Matryoshka po szerokości](cactus-compute--cactus/t4.svg)

| | |
| --- | --- |
| Kategoria | `model-architecture` |
| Commity | [`fd873c30dd0c`](https://github.com/cactus-compute/cactus/commit/fd873c30dd0c6084e7fbd92e7994b54b71050bce) wprowadzenie: Matryoshka po d_model, [`9fbe8b484dee`](https://github.com/cactus-compute/cactus/commit/9fbe8b484dee3f99ce73765df9fe92e5fb4e8ce8) Matryoshka wewnątrz FFN, [`f2710bfcf95f`](https://github.com/cactus-compute/cactus/commit/f2710bfcf95f1ad21d44d239db994ed5279dbc50) ladder po głębokości (rungs, `ladder_pool`, `exit_depth`), [`d06bafb90b88`](https://github.com/cactus-compute/cactus/commit/d06bafb90b88bfe9979c7ff6e981ffc7f2abab22) `ladder_order` zachowany w wyciętych rungach |
| PR | [#2](https://github.com/cactus-compute/cactus/pull/2) |
| unpolar | **brak**: wycięte warstwy zmieniają odczyty modelu, a qwen35 nie był trenowany z ladder |

**Problem.** Jeden model ma działać na zegarku i na laptopie. Osobne trenowanie każdego rozmiaru jest drogie, a zwykłe wycięcie warstw z gotowego modelu niszczy jakość.

**Mechanizm.** W marcu 2026 `export_submodel` ([`fd873c30dd0c`](https://github.com/cactus-compute/cactus/commit/fd873c30dd0c6084e7fbd92e7994b54b71050bce)) wycinał z pełnego checkpointu model o mniejszym `d_model` (Matryoshka Representation Learning, MRL). Cztery dni później [`9fbe8b484dee`](https://github.com/cactus-compute/cactus/commit/9fbe8b484dee3f99ce73765df9fe92e5fb4e8ce8) („FFN interior matryoshka (proper MRL)”) zostawił `d_model` i ciął tylko wewnętrzny wymiar FFN, czynnikami 2, 4 i 8. Needle 3 ([`f2710bfcf95f`](https://github.com/cactus-compute/cactus/commit/f2710bfcf95f1ad21d44d239db994ed5279dbc50)) tnie po głębokości. `ladder_layer_indices` wybiera bloki bisekcją: zawsze pierwszy i ostatni, potem środek największej luki. Dla 20 bloków kolejność to 0, 19, 9, 14, 4, 6, 11, 16, … (wyliczone z kodu HEAD). Każdy płytszy rung jest więc podzbiorem głębszego. `ladder_slice` bierze wybrane bloki ze stosu wag i przenumerowuje miejsca engramu, warstwy globalne i wiersze głowic probe. W treningu `ladder_pool` dokłada do straty rungi z `ladder_depths` i `ladder_widths`, a `exit_depth` uczy głowice czytać tylko wiersze podsieci. [`d06bafb90b88`](https://github.com/cactus-compute/cactus/commit/d06bafb90b88bfe9979c7ff6e981ffc7f2abab22) zapisuje `ladder_order` w wyciętym rungu, żeby dalsze cięcie zachowało kolejność rodzica. `needle build --layers N` eksportuje rung do `.cact`. Nagłówek z geometrią (T3) pozwala jednej binarce uruchomić każdy rung.

**Efekt.** README Needle 3 ([`d835fb487a1a`](https://github.com/cactus-compute/cactus/commit/d835fb487a1a0ab688b110dbcd2b63b31ea246b9)): „trained so that every depth from 2 to 20 layers is a deployable model” i „a subnetwork as small as 2 layers, fine-tuned on one product's tools, runs optimally on devices far smaller than the full model needs”. Do tego „Fine-tuning on DroidCall lifts every subnetwork by 18 to 36 points, and from 4 layers up the tuned subnetwork passes DeepSeek V4 Flash, starting at 29M parameters”. To pomiary jakości; commity nie podają szybkości poszczególnych rungów.

**Koszty i ograniczenia.** Trening z wieloma rungami kosztuje dodatkowe forwardy. Pełny model może tracić na jakości przez to, że bloki muszą działać też w podsieciach. Rung bez fine-tuningu jest słabszy niż model trenowany od razu w tym rozmiarze; README pokazuje dopiero rungi po fine-tuningu.

**Jak przenieść do innych silników.** To technika treningu, nie runtime'u. Silnik potrzebuje tylko formatu, który przyjmuje dowolną liczbę warstw (geometria w nagłówku, T3). Przydaje się dostawcom modeli na wiele klas urządzeń: mobilne, embedded i przeglądarki.

**Przydatność dla unpolar.** Brak. Basal `qwen35` nie był trenowany z ladder, więc wycięcie warstw dałoby odczyty dalekie od 0,01 względem stocka (MODEL-05). Nie jest to też dozwolona pochodna (MODEL-04: brak, trym słownika, destylowany student).

### T5. Engram: pamięć n-gramowa czytana gatherem zamiast mnożenia macierzy

![T5: Engram: pamięć n-gramowa czytana gatherem zamiast mnożenia macierzy](cactus-compute--cactus/t5.svg)

| | |
| --- | --- |
| Kategoria | `model-architecture` |
| Commity | [`43f10729d818`](https://github.com/cactus-compute/cactus/commit/43f10729d818f3ae3cf3de5b2d7e422385877507) wprowadzenie w `main` (Needle 2), [`f2710bfcf95f`](https://github.com/cactus-compute/cactus/commit/f2710bfcf95f1ad21d44d239db994ed5279dbc50) Needle 3: głowy seed i nowe miejsca, [`d835fb487a1a`](https://github.com/cactus-compute/cactus/commit/d835fb487a1a0ab688b110dbcd2b63b31ea246b9) opis w README |
| PR | — |
| unpolar | **brak**: zmiana architektury modelu |

**Problem.** Mały model ma mało pojemności na wiedzę leksykalną, a każdy dodatkowy parametr w matmulu kosztuje obliczenia przy każdym tokenie.

**Mechanizm.** `engram_indices` w `architecture.py` haszuje ostatnie 2 i 3 tokeny osobno dla każdej głowy. Ziarno to stała razy (indeks rzędu · stride + głowa + 1), potem `acc = (acc ^ token[t-j]) * PRIME` dla kolejnych tokenów, `acc ^= acc >> 15` i reszta z dzielenia przez liczbę slotów. Moduł `Engram` trzyma tablice `(num_tables, slots, sub_dim)`, w domyślnej konfiguracji 18 432 sloty i `sub_dim` 128. Pobiera z nich wiersze gatherem, zeruje te, dla których n-gram jeszcze nie istnieje (`ngram_ok`), i rzutuje wynik przez `key_proj` i `value_proj`. Wartości przechodzą przez przyczynową konwolucję z 4 tapami. Bloki w miejscach engramu (domyślnie 3, 7, 11, 15, 19) czytają te K i V. Tablice nazywają się `embedding`, więc eksport kwantyzuje je w CQ jak inne macierze (T1).

**Efekt.** README Needle 3 ([`d835fb487a1a`](https://github.com/cactus-compute/cactus/commit/d835fb487a1a0ab688b110dbcd2b63b31ea246b9)): „Most of its parameters sit in the engram, so the 121M model does the arithmetic of a 50M one”. Interpretacja: ok. 71M parametrów leży w tablicach czytanych gatherem. Commity nie podają czasu ani jakości z engramem i bez niego.

**Koszty i ograniczenia.** Tablice zajmują miejsce w pliku i są czytane losowo, co na słabym sprzęcie oznacza chybienia cache. Wartości engramu zajmują pozycje w budżecie KV (4,42 MB z 11,5 MiB w domyślnej konfiguracji, T7). Hasze kolidują, więc różne n-gramy dzielą sloty.

**Jak przenieść do innych silników.** Wymaga modelu trenowanego z engramem. Runtime potrzebuje tylko haszu tokenów, gathera z tablicy (najlepiej mapowanej) i dwóch małych matmuli. Pasuje do urządzeń, które mają więcej pamięci flash niż mocy obliczeniowej: mikrokontrolerów, zegarków i przeglądarek.

**Przydatność dla unpolar.** Brak. To zmiana architektury, a unpolar dopuszcza tylko modele basal z tą samą architekturą, tokenizerem i formatem promptu (REQ-BASAL-MODELS).

### T6. Monarch Hadamard MLP zamiast gęstej FFN

![T6: Monarch Hadamard MLP zamiast gęstej FFN](cactus-compute--cactus/t6.svg)

| | |
| --- | --- |
| Kategoria | `model-architecture` |
| Commity | [`bc3a3ddf3767`](https://github.com/cactus-compute/cactus/commit/bc3a3ddf37672d462b6a50dae47566ec4322bb37) FFN wyłączona domyślnie, residual z bramkami sigmoid, [`43f10729d818`](https://github.com/cactus-compute/cactus/commit/43f10729d818f3ae3cf3de5b2d7e422385877507) wprowadzenie `HadamardMLP`, [`d835fb487a1a`](https://github.com/cactus-compute/cactus/commit/d835fb487a1a0ab688b110dbcd2b63b31ea246b9) „Monarch Hadamard MLP in place of the FFN” |
| PR | — |
| unpolar | **brak**: zmiana architektury modelu |

**Problem.** W małym transformerze gęsta FFN to zwykle większość parametrów i obliczeń bloku. Usunięcie jej w marcu ([`bc3a3ddf3767`](https://github.com/cactus-compute/cactus/commit/bc3a3ddf37672d462b6a50dae47566ec4322bb37), „No FFN by default”, razem z bramkami sigmoid na residualach) zostawiło blok bez mieszania kanałów poza attention.

**Mechanizm.** `HadamardMLP` dopełnia `d_model` do potęgi dwójki n (768 → 1024) i rozkłada n na dwa bloki: `_hada_blocks(1024)` daje 32 × 32. Wektor jest traktowany jako macierz 32 × 32 i mnożony z lewej i z prawej przez dwie trenowane macierze 32 × 32 (`_kron_apply`, iloczyn Kroneckera). Obie startują jako znormalizowane macierze Walsha-Hadamarda (`_walsh_init`). Przebieg: przekątna d₁, iloczyn Kroneckera, stała permutacja p₁, `silu(d2 * cond * z + b2)`, drugi iloczyn i permutacja p₂, przekątna d₃, trzeci iloczyn, przekątna d₄ i obcięcie do 768. `cond = 1 + softmax(x @ cond_v) @ cond_u` to warunkowanie rzędu 8. W `.cact` przekątne i bramki zostają w FP16.

**Efekt.** Commity nie podają pomiarów. Interpretacja z kodu HEAD: warstwa ma 25 600 parametrów (6 × 32² w czynnikach, 5 × 1024 w przekątnych, 768 × 8 + 8 × 1024 w warunkowaniu). Typowa gęsta FFN 768 → 3072 → 768 ma 4 718 592. Mnożenie wektora przez iloczyn Kroneckera to 2 · 32³ mnożeń zamiast 1024².

**Koszty i ograniczenia.** Iloczyn Kroneckera daje strukturalnie ograniczoną macierz (Monarch), więc pojemność jest mniejsza niż gęstej FFN. Permutacje i małe matmule słabo wykorzystują jednostki macierzowe zbudowane dla dużych GEMM.

**Jak przenieść do innych silników.** Wymaga modelu z tą warstwą. Runtime potrzebuje batched matmuli 32 × 32, permutacji i operacji elementwise; przy małych wymiarach można je złączyć w jeden kernel. Przydaje się w silnikach na mikrokontrolery i do WASM, gdzie liczy się liczba parametrów.

**Przydatność dla unpolar.** Brak. Qwen35 ma gęstą FFN wytrenowaną w basal, a zmiana architektury jest wykluczona (REQ-BASAL-MODELS).

### T7. Okno KV liczone ze stałego budżetu bajtów: warstwy lokalne, globalne i GQA z int8

![T7: Okno KV liczone ze stałego budżetu bajtów: warstwy lokalne, globalne i GQA z int8](cactus-compute--cactus/t7.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`2deb4f58e55d`](https://github.com/cactus-compute/cactus/commit/2deb4f58e55dc373aacd93b1f523123e8b8db210) wprowadzenie GQA, [`43f10729d818`](https://github.com/cactus-compute/cactus/commit/43f10729d818f3ae3cf3de5b2d7e422385877507) `KV_BUDGET_BYTES` i `kv_budget_window`, [`f2710bfcf95f`](https://github.com/cactus-compute/cactus/commit/f2710bfcf95f1ad21d44d239db994ed5279dbc50) okno 1024 z warstwami globalnymi, głowy QK 48 i V 64, 2 głowy KV, A8 dla K i V |
| PR | — |
| unpolar | **częściowa**: liczenie pamięci na pozycję przenosi się na dobór n_ctx i n_ubatch; okno przesuwne wymaga modelu trenowanego z nim |

**Problem.** Na telefonie i zegarku KV cache rośnie z kontekstem i przy długiej rozmowie może przekroczyć pamięć urządzenia. Silnik musi wiedzieć z góry, ile pozycji zmieści.

**Mechanizm.** Needle liczy okno kontekstu z budżetu w bajtach (`architecture.py`). `KV_BUDGET_BYTES = 11 * 1024 * 1024 + 512 * 1024`, czyli 11,5 MiB. Jedna pozycja w jednej warstwie kosztuje K (`num_kv_heads × qk_head_dim` bajtów int8), V (`num_kv_heads × v_head_dim` bajtów int8) i skalę f32 na każde 32 wartości. Jedna pozycja w miejscu engramu kosztuje `d_model` bajtów plus skale. Przy oknie przesuwnym `kv_budget_window` najpierw liczy stały koszt warstw lokalnych i engramu przy pełnym oknie. Resztę budżetu dzieli między warstwy globalne i zaokrągla w dół do wielokrotności 32, z minimum 160 pozycji. `effective_kv_window` bierze mniejszą z tej wartości i `kv_window` z treningu. Needle 3 zmniejsza też K: 12 głów zapytań dzieli 2 głowy KV (GQA, od [`2deb4f58e55d`](https://github.com/cactus-compute/cactus/commit/2deb4f58e55dc373aacd93b1f523123e8b8db210)), a `qk_head_dim` 48 jest mniejsze niż `v_head_dim` 64. `kv_bits` i `kv_window` są zapisane w `.cact` (T3), a model trenuje się z A8 dla K i V (T2).

**Efekt.** Commity nie podają pomiarów. Wyliczenie dla domyślnej konfiguracji z `config.py` (20 warstw, 4 globalne, okno 1024, 5 miejsc engramu): pozycja w warstwie to 252 B (96 B K, 128 B V, 28 B skal). Warstwy lokalne zajmują 4 128 768 B, engram 4 423 680 B, a warstwom globalnym zostaje 3456 pozycji (3 483 648 B).

**Koszty i ograniczenia.** Warstwy lokalne nie widzą tokenów dalej niż 1024 pozycje wstecz, więc długi kontekst czytają tylko 4 warstwy globalne. Budżet jest stałą w kodzie, nie parametrem urządzenia. KV w 8 bitach wymaga treningu z tą numeryką (T2).

**Jak przenieść do innych silników.** Każdy silnik może liczyć maksymalny kontekst z budżetu zamiast z flagi. Kroki: (1) bajty na pozycję dla każdego typu warstwy, z precyzją KV i skalami, (2) stały koszt warstw z oknem, (3) reszta budżetu dla warstw z pełnym kontekstem. Okno przesuwne i GQA wymagają modelu trenowanego z nimi.

**Przydatność dla unpolar.** Częściowa. W `qwen35` KV mają tylko 6 warstw pełnej attention (12,6 MB przy n_ctx 1024, ok. 12,3 KB na pozycję). Stan rekurencyjny 18 warstw Gated DeltaNet (40,4 MB) nie zależy od n_ctx. Ten sam rachunek budżetu, z dwoma składnikami, wyznacza n_ctx i n_ubatch pod limit 130 MB przy 11,1 MB marginesu (karta O10). Okna przesuwnego nie da się dodać bez treningu. KV w 8 bitach to ok. 6 MB oszczędności i dryf, który trzeba zmieścić w 0,01 (karta O11). Następny krok: wpisać ten wzór do ledgera BasalRuntime, zmierzyć `q8_0` dla K i V na floor iPhonie (szczyt `phys_footprint` z trzech świeżych procesów, odczyty względem stocka b12110).

### T8. GEMV na wagach CQ bez dekwantyzacji: aktywacja obracana raz, wagi zostają kodami

![T8: GEMV na wagach CQ bez dekwantyzacji: aktywacja obracana raz, wagi zostają kodami](cactus-compute--cactus/t8.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`ae1a8dee4639`](https://github.com/cactus-compute/cactus/commit/ae1a8dee463912d383b49cd319f2a5cdc8690f91) wprowadzenie: runtime MLX z kernelami CQ |
| PR | [#191](https://github.com/cactus-compute/cactus/pull/191) |
| unpolar | **częściowa**: ta sama zasada co karta O07, ale kod Metal i kody 1–4-bitowe się nie przenoszą |

**Problem.** Checkpoint Nemotron-H 120B z wagami CQ w 1–4 bitach (rate wybierany per macierz) ma działać na Macu. Rozpakowanie wag do bf16 przed mnożeniem oznaczałoby czytanie i trzymanie 16 bitów na wagę zamiast kilku.

**Mechanizm.** `CQLinear.matmul` (`cactus/mlx/ops.py`) uruchamia dwa kernele przez `mx.fast.metal_kernel`.

1. `prepare_permute.metal` raz na wektor wejściowy mnoży x przez skalę kolumn `a` (FP8 E4M3) i liczy FWHT na każdej grupie 128 (`cq_fwht`: 4 wartości na wątek, 32 wątki przez `simd_shuffle_xor`). Potem dzieli przez 128 i zapisuje wynik w `SLOTS` kopiach permutowanych po 16 współrzędnych. Każdy wariant permutacji, którego mogą użyć kody wag, jest więc gotowy jako ciągły blok.
2. `matvec_lut.metal` albo `matvec_int.metal` przydziela jedną simdgroup (32 wątki) na wiersz wyjścia; wątek bierze blok 16 wag. Kod bloku (`cq_value` w `common.metal`) zawiera numer permutacji (slot), wzór 8 amplitud, 7 bitów znaku (ósmy znak wynika z parzystości), indeks i₁ do 4-wymiarowego codebooka i indeks i₂ do drugiego. Interpretacja: przypomina to kody kratowe w stylu QuIP#. Iloczyn liczy się z wartości codebooka i odpowiedniej kopii permutowanego x, a potem mnoży przez normę grupy w FP8 i skalę wiersza. `simd_sum` sumuje wynik. `matvec_int` działa, gdy wartości codebooka są całkowite: wtedy siedzą jako int8 w słowach, a znak nakłada XOR na bit znaku float. `matvec_lut` używa tablicy float.

Rate'y (`RATE_BYTES` w `checkpoint.py`): `1-ffq` 16 B na 128 wag, `15-ffq` 24 B, `2-ffq` 32 B, `4-ffq` 64 B. Ten ostatni ma dwa kody, a wynik to `v / 0.93 + 0.28 * residual`. Kernele są kompilowane raz na (rodzaj, rate, codebook) z `math_mode: safe` i trzymane w słowniku `_kernels`.

**Efekt.** PR #191 nie podaje pomiarów szybkości. Walidacja: „27 CQ inference and entry-point tests pass, including real checkpoint embedding and fused-kernel checks” i „Real model generation through the installed wheel exactly matches the previous 103-token response with verified MTP”. Skrypt `nemotron_validate.py` wymaga błędu względnego L2 poniżej 2e-5 wobec referencji arytmetycznej w NumPy.

**Koszty i ograniczenia.** Aktywacja zajmuje `SLOTS` razy więcej miejsca. Kernel to GEMV: każdy token czyta kody wag od nowa, bez kafelkowania między tokenami. Interpretacja: prefill długiego promptu jest więc ograniczony przepustowością pamięci jak dekodowanie. Kod działa tylko na Metal.

**Jak przenieść do innych silników.** Zasada ogólna: jeśli wagi są przechowywane po ortogonalnej transformacji, przekształć aktywację raz (koszt O(K log K)) zamiast wag (O(N·K)). Wtedy iloczyn liczy się w dziedzinie przekształconej, bezpośrednio z kodów. Na CPU odpowiednikiem jest kwantyzacja aktywacji do int8 i iloczyny int8 na wagach Q8_0, bez bufora F32. Dotyczy wszystkich silników z kwantyzacją wektorową albo rotacyjną (QuIP#, AQLM, CQ).

**Przydatność dla unpolar.** Częściowa. Na iOS backend BLAS w b12110 dekwantyzuje każdą macierz Q8_0 do F32 przed `cblas_sgemm`, co tworzy 26,9 MB scratchu Accelerate ([raport llama.cpp, T16](ggml-org--llama.cpp.md#t16-backend-blas-wagi-dekwantyzowane-do-f32-i-cblas_sgemm-dla-ubatchy-od-32-tokenów)). Cactus pokazuje tę samą zasadę co karta O07: przekształcić aktywację, wag nie ruszać. W ggml odpowiednikiem jest ścieżka Q8_0 × Q8_0 z aktywacją kwantyzowaną do Q8_0. Kernel Metal, kody 1–4-bitowe i rotacja się nie przenoszą (reguła Q8_0). Następny krok należy do karty O07: wyłączyć BLAS dla `MUL_MAT` z wagami Q8_0, zmierzyć ms na element i szczyt pamięci na floor iPhonie.

### T9. MTP z weryfikacją: drafty z głowicy MTP i dokładne cofanie stanu Mamba

![T9: MTP z weryfikacją: drafty z głowicy MTP i dokładne cofanie stanu Mamba](cactus-compute--cactus/t9.svg)

| | |
| --- | --- |
| Kategoria | `speculative-decoding` |
| Commity | [`ae1a8dee4639`](https://github.com/cactus-compute/cactus/commit/ae1a8dee463912d383b49cd319f2a5cdc8690f91) wprowadzenie, [`74a3e4431b88`](https://github.com/cactus-compute/cactus/commit/74a3e4431b88a0f5f8e0608cb0578d17f3139848) tańszy prefill MTP (T10), [`02a44ebbcdb8`](https://github.com/cactus-compute/cactus/commit/02a44ebbcdb8e092e236c801b5cbc90891bf8943) wspólne sprawdzenie ścieżki dekodowania |
| PR | [#191](https://github.com/cactus-compute/cactus/pull/191), [#196](https://github.com/cactus-compute/cactus/pull/196), [#197](https://github.com/cactus-compute/cactus/pull/197) |
| unpolar | **brak**: unpolar nic nie generuje |

**Problem.** Dekodowanie modelu 120B po jednym tokenie jest ograniczone czytaniem wag. Nemotron-H ma głowicę MTP, która przewiduje kolejne tokeny. Weryfikacja kilku tokenów naraz wymaga jednak cofania stanu, gdy draft zostanie odrzucony. Dla warstw Mamba nie wystarczy przycięcie cache jak dla KV, bo stan rekurencyjny po bloku zawiera już wpływ odrzuconych tokenów.

**Mechanizm.** `MTPDecoder` (`nemotron_speculative.py`):

1. Głowica MTP (`MTPHead`: blok attention i blok MoE z checkpointu `mtp`) proponuje tokeny greedy z ukrytego stanu ostatniego tokenu. Przestaje, gdy prawdopodobieństwo spadnie poniżej `min_draft_prob` (domyślnie 0,8). Budżet draftu startuje od 2. Rośnie o 1 po 4 kolejnych w pełni przyjętych blokach, do `draft_tokens` (domyślnie 3, maksymalnie 7), i spada do 1 po odrzuceniu.
2. `VerifyGraph` (`nemotron_verify.py`) liczy model docelowy na `[seed, d1, …]` (1–8 tokenów) w jednym przebiegu. Warstwy Mamba idą przez kernel `ssm_verify.metal` (krótki skan rekurencji, jedna simdgroup na parę głowa i kanał, każdy wątek trzyma część stanu). Ten ma tryb `SNAPSHOTS`, zapisujący stan po każdym tokenie, i tryb zapisujący tylko stan końcowy. Graf używa trybu bez kopii. Attention dopisuje K i V token po tokenie. `VerificationState` zapamiętuje stany Mamba sprzed bloku.
3. Przyjęty zostaje najdłuższy prefiks, w którym draft równa się argmax modelu, i jeden token od modelu. Jeśli przyjęto wszystko, stan końcowy staje się nowym stanem. Jeśli nie, `commit` przywraca stany sprzed bloku, przycina KV i jeszcze raz przepuszcza przez graf tylko przyjęty prefiks, co daje dokładny stan. Cache głowicy MTP jest przycinany osobno.

Ścieżka działa tylko dla greedy; inne samplery, `kv_bits` albo `draft_model` wracają do zwykłego `mlx_lm.stream_generate`.

**Efekt.** Commity nie podają przyspieszenia MTP. PR #191: wynik z MTP „exactly matches the previous 103-token response”. `bench_decode.py` mierzy prefill i dekodowanie przy batch 1, ale jego wyników nie ma w repozytorium.

**Koszty i ograniczenia.** Odrzucenie kosztuje dodatkowy skan prefiksu. Tryb bez snapshotów oszczędza pamięć (n kopii stanu), a płaci tylko przy odrzuceniu. Attention w weryfikacji liczy tokeny po kolei, więc nie wykorzystuje równoległości bloku. Prefill w trybie MTP idzie kawałkami po 4 tokeny, bo głowica MTP potrzebuje stanów ukrytych.

**Jak przenieść do innych silników.** Dotyczy każdego silnika ze speculative decoding na modelach z warstwami rekurencyjnymi (Mamba, Gated DeltaNet, RWKV). Kroki: (1) zapisać stan rekurencyjny przed blokiem weryfikacji, (2) skan bloku bez kopii pośrednich, (3) przy częściowym przyjęciu przywrócić stan i jeszcze raz przeskanować przyjęty prefiks. Alternatywa to snapshot po każdym tokenie, szybszy przy częstych odrzuceniach, ale droższy pamięciowo.

**Przydatność dla unpolar.** Brak. Unpolar robi jeden forward po prompcie i softmax po logitach kodów opcji; nie ma dekodowania, więc speculative decoding nie ma czego przyspieszyć.

### T10. Prefill bez logitów dla pozycji pośrednich: lm_head raz, na ostatniej pozycji

![T10: Prefill bez logitów dla pozycji pośrednich: lm_head raz, na ostatniej pozycji](cactus-compute--cactus/t10.svg)

| | |
| --- | --- |
| Kategoria | `sampling-output` |
| Commity | [`74a3e4431b88`](https://github.com/cactus-compute/cactus/commit/74a3e4431b88a0f5f8e0608cb0578d17f3139848) wprowadzenie |
| PR | [#196](https://github.com/cactus-compute/cactus/pull/196) |
| unpolar | **częściowa**: llama.cpp już liczy LM head tylko dla tokenów z logitami |

**Problem.** Prefill w trybie MTP (T9) szedł kawałkami po 4 tokeny. Każdy kawałek wywoływał `forward_hidden`, które liczyło też logity na cały słownik, choć używane były tylko logity ostatniej pozycji promptu. Embedding kawałka był liczony drugi raz dla cache głowicy MTP.

**Mechanizm.** Diff w `MTPDecoder.prefill`: embedding kawałka jest liczony raz i podawany jako `input_embeddings` do modelu oraz do `head.cache_inputs`. Wynik logitów z kawałka jest odrzucany (`_, hidden = ...`), a `mx.eval` nie wymusza już ich obliczenia; leniwy graf MLX ich nie liczy. Po pętli `self.logits = self.model.lm_head(previous)[0, -1]` liczy jedną projekcję na słownik dla ostatniej pozycji.

**Efekt.** PR #196, „on Apple M3, using four-token chunks and a 16K-vocabulary projection”: 256 tokenów 28,53 ms → 11,48 ms (2,48×), 1024 tokeny 117,90 ms → 42,66 ms (2,76×). Autor zastrzega: „gains on full model behavour will of course be smaller, this benchmark only isolates the removed work”.

**Koszty i ograniczenia.** Brak kosztów, wynik jest identyczny („identical seeds, final logits, hidden state, target cache, and draft cache”). Zysk rośnie ze stosunkiem rozmiaru słownika do szerokości modelu i z długością promptu.

**Jak przenieść do innych silników.** Każdy silnik powinien liczyć LM head tylko dla pozycji, których logity są potrzebne. Najprościej wyciąć wiersze ukryte przed ostatnią normą i LM head. W silnikach z leniwym grafem (MLX, JAX) wystarczy nie żądać wyniku.

**Przydatność dla unpolar.** Częściowa. Llama.cpp liczy logity tylko dla tokenów z `batch.logits[i]` i odrzuca pozostałe wiersze przed LM head ([raport llama.cpp, T8](ggml-org--llama.cpp.md#t8-logity-tylko-dla-wybranych-tokenów-bufor-wyjściowy-out_ids-i-limit-n_outputs_max)). Ten sam mechanizm w ExecuTorch dał 284 → 162 MB aktywacji ([raport ExecuTorch, T8](pytorch--executorch.md#t8-logits-tylko-dla-ostatniego-tokenu)). W unpolar LM head ma 40 000 wierszy, więc liczenie logitów dla 256 tokenów stanu byłoby drogie. Następny krok: sprawdzić w BasalRuntime, że flaga logitów jest ustawiona tylko na ostatnim tokenie stanu i pytania, i ustawić `n_outputs_max = 1`, co odbiera rezerwację bufora logitów dla całego ubatcha (karta O10).

### T11. Dekodowanie w skompilowanych segmentach: warstwy Mamba i MoE w mx.compile, attention poza grafem

![T11: Dekodowanie w skompilowanych segmentach: warstwy Mamba i MoE w mx.compile, attention poza grafem](cactus-compute--cactus/t11.svg)

| | |
| --- | --- |
| Kategoria | `graphs-compilation` |
| Commity | [`ae1a8dee4639`](https://github.com/cactus-compute/cactus/commit/ae1a8dee463912d383b49cd319f2a5cdc8690f91) wprowadzenie, [`02a44ebbcdb8`](https://github.com/cactus-compute/cactus/commit/02a44ebbcdb8e092e236c801b5cbc90891bf8943) jedno sprawdzenie i powrót do zwykłego forwardu dla cache z paddingiem |
| PR | [#191](https://github.com/cactus-compute/cactus/pull/191), [#197](https://github.com/cactus-compute/cactus/pull/197) |
| unpolar | **brak**: dotyczy dekodowania w MLX |

**Problem.** Dekodowanie jednego tokenu w MLX to wiele małych operacji na warstwę. Narzut ich budowania i wysyłania jest porównywalny z pracą. `mx.compile` łączy operacje, ale wymaga stałych kształtów, a KV cache attention rośnie z każdym tokenem.

**Mechanizm.** `DecodeGraph` (`nemotron_decode.py`) dzieli warstwy modelu na segmenty. Każdy ciąg warstw Mamba (M) i MoE (E) między warstwami attention (*) staje się jedną funkcją `mx.compile`. Stany rekurencyjne wchodzą do niej jako argumenty i wychodzą jako wyniki, więc kształty są stałe. Warstwy attention działają poza grafem z KV cache (`update_and_fetch`). Embedding też jest poza grafem, a końcówka (`norm_f` i `lm_head`) ma osobną skompilowaną funkcję. Ścieżka działa tylko dla wejścia o kształcie (1, 1) i cache bez `lengths` i `left_padding` (`_can_decode`). PR #197 („share one decode-cache eligibility check between __call__ and forward_hidden as currently they have different behaviour”) sprawia, że cache z paddingiem wraca do zwykłego forwardu zamiast rzucać błąd. Ten sam podział stosuje `VerifyGraph` (T9).

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Graf jest kompilowany przy pierwszym dekodowaniu. Prefill i batch większy niż 1 idą zwykłą ścieżką `mlx_lm`.

**Jak przenieść do innych silników.** W silnikach z kompilacją grafu (CUDA Graphs, `torch.compile`, MLX) kompiluj fragmenty o stałych kształtach, a operacje z dynamicznym indeksowaniem (KV cache, embedding) zostaw między nimi. Stan rekurencyjny przekazuj jako argument i wynik.

**Przydatność dla unpolar.** Brak. Unpolar nie dekoduje i nie używa MLX. Llama.cpp ma własne ponowne użycie grafu.

### T12. MoE w dwóch wywołaniach kernela: GEMV po indeksach ekspertów z ReLU do kwadratu w epilogu

![T12: MoE w dwóch wywołaniach kernela: GEMV po indeksach ekspertów z ReLU do kwadratu w epilogu](cactus-compute--cactus/t12.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`ae1a8dee4639`](https://github.com/cactus-compute/cactus/commit/ae1a8dee463912d383b49cd319f2a5cdc8690f91) wprowadzenie |
| PR | [#191](https://github.com/cactus-compute/cactus/pull/191) |
| unpolar | **brak**: qwen35 nie ma ekspertów |

**Problem.** Ekspert MoE w Nemotron-H to `up`, ReLU do kwadratu i `down`. Zbieranie wag wybranych ekspertów i osobne kernele aktywacji kopiowałyby wagi albo zapisywały wynik pośredni kilka razy.

**Mechanizm.** `CQExperts` trzyma wszystkich ekspertów jednej warstwy w jednej macierzy CQ (`experts × N` wierszy). `up.matmul(x, indices, broadcast=True, expert_rows=..., relu2=True)` uruchamia jeden kernel `matvec` z siatką `y` równą liczbie par (token, ekspert). Kernel liczy wiersz `expert * N + row` i przy `BROADCAST` bierze ten sam permutowany x dla wszystkich top-k ekspertów tokenu (`token = pair / TOPK`). Przy `RELU2` podnosi `max(v, 0)` do kwadratu przed zapisem. `down.matmul(h, indices)` liczy drugą macierz, każda para na własnym wierszu h, a sumę ważoną wynikami routera robi kod MLX poza kernelem. Macierz bramki routera jest małą macierzą CQ dekodowaną do bf16 raz przy ładowaniu (`op.gather(mx.arange(op._n))`).

**Efekt.** Commity nie podają pomiarów; zgodność sprawdza `tests/mlx_inference/test_fused_activation.py`.

**Koszty i ograniczenia.** Kernel jest GEMV na parę (token, ekspert), więc tokeny wybierające tego samego eksperta czytają jego wagi osobno. Interpretacja: przy batchu i długim prefillu to gorsze niż grupowanie tokenów po ekspertach.

**Jak przenieść do innych silników.** Dla MoE na GPU: indeks eksperta w siatce kernela zamiast kopiowania wag, aktywacja w epilogu `up`, ten sam wektor wejściowy dla top-k ekspertów. Przy dużym batchu warto grupować tokeny po ekspertach.

**Przydatność dla unpolar.** Brak. `qwen35` nie ma warstw MoE, a kernel jest dla Metal.

### T13. Embedding jako gather z mapowanego pliku: na GPU trafiają tylko wiersze żądanych tokenów

![T13: Embedding jako gather z mapowanego pliku: na GPU trafiają tylko wiersze żądanych tokenów](cactus-compute--cactus/t13.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`ae1a8dee4639`](https://github.com/cactus-compute/cactus/commit/ae1a8dee463912d383b49cd319f2a5cdc8690f91) wprowadzenie |
| PR | [#191](https://github.com/cactus-compute/cactus/pull/191) |
| unpolar | **brak**: llama.cpp już czyta z mapowanego embeddingu tylko potrzebne wiersze |

**Problem.** Tablica embeddingu dużego modelu to wiele milionów parametrów, a w kroku dekodowania potrzebny jest jeden wiersz. Wczytanie całej tablicy do pamięci GPU zajmuje miejsce bez potrzeby.

**Mechanizm.** `CQEmbedding` („Direct row-offset index into the file mapping; only requested rows reach Metal”) trzyma kody, normy, skale `c` i `norm_scale` jako widoki `mmap` na plik checkpointu. `Checkpoint.mapped_tensor` tworzy dla każdego tensora osobne mapowanie od strony wyrównanej do `mmap.ALLOCATIONGRANULARITY`, które „does not retain the whole checkpoint”. Dla tokenów z wejścia NumPy wybiera wiersze z widoków i kopiuje do MLX tylko je. Kernel `gather.metal` dekoduje je (`cq_decode`, odwrotna FWHT, normy i skale FP8) do bf16, 32 wątki na grupę 128. Identyfikatory tokenów są sprawdzane na CPU (`IndexError` dla tokenu spoza słownika). Pozostałe macierze są kopiowane do pamięci MLX przy ładowaniu, ale w postaci kodów (T8). Po załadowaniu `load` zamyka checkpoint, woła `gc.collect()` i `mx.clear_cache()`.

**Efekt.** Commity nie podają, ile pamięci oszczędza ta ścieżka.

**Koszty i ograniczenia.** Każdy krok kopiuje wiersze z CPU do GPU. Na Apple silicon pamięć jest wspólna, więc to tania kopia. Pierwszy dostęp do strony pliku to odczyt z dysku.

**Jak przenieść do innych silników.** Dla dużego słownika: embedding jako widok `mmap`, gather po stronie CPU albo kernelem z mapowanego bufora, bez kopiowania tablicy do pamięci urządzenia. Przy wspólnej pamięci (Apple, telefony) zysk jest największy.

**Przydatność dla unpolar.** Brak. Llama.cpp na CPU wskazuje `token_embd` w głąb mapowania, a `get_rows` dekwantyzuje tylko wybrane wiersze ([raport ExecuTorch, T27](pytorch--executorch.md#t27-kwantyzacja-poza-gemm-embedding-8-4-i-2-bit-neon-quantize-i-choose_qparams)). Tied embedding w `qwen35` i tak czyta całą tablicę w LM head dla ostatniego tokenu.

### T14. Resize i normalizacja obrazu w jednym kernelu Metal

![T14: Resize i normalizacja obrazu w jednym kernelu Metal](cactus-compute--cactus/t14.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`44f8e0ec1ec7`](https://github.com/cactus-compute/cactus/commit/44f8e0ec1ec71dddf028e7c37635cce01b3cdcc5) wprowadzenie |
| PR | [#195](https://github.com/cactus-compute/cactus/pull/195) |
| unpolar | **brak**: unpolar nie przetwarza obrazów |

**Problem.** Preprocessing obrazu dla modelu wizyjnego (antialiased bicubic resize jak w PyTorch, potem normalizacja do CHW) był w NumPy. Robił pełną kopię float32, osobne przejścia po kolumnach i wierszach w pętli Pythona, potem normalizację. Dla zdjęcia 12 MP trwało to dłużej niż prefill krótkiego promptu.

**Mechanizm.** `_bicubic_taps` liczy raz (z `lru_cache`) wagi i indeksy tapów dla każdej kolumny i wiersza wyjścia, wektorowo w NumPy. Kernel `bicubic_resize.metal` przydziela jeden wątek na piksel wyjścia. Wątek czyta piksele uint8, sumuje po tapach wierszy i kolumn, liczy `(total / 255 - mean) / std` i zapisuje trzy kanały w układzie CHW. `load_image` zwraca tablicę RGB bez kopii, jeśli obraz już jest RGB.

**Efekt.** PR #195: obraz 1920 × 1080 29,9 ms i 102 MB → 2,4 ms i 42 MB; 4032 × 3024 277,7 ms i 325 MB → 5,8 ms i 144 MB; 8000 × 6000 882,0 ms i 909 MB → 21,2 ms i 451 MB. Z dekodowaniem JPEG: 4032 × 3024 303,2 ms → 27,2 ms. „Output matches the previous NumPy path within 2e-6”.

**Koszty i ograniczenia.** Tylko Metal; kernel nie wykorzystuje rozdzielności filtra (każdy wątek liczy pełną sumę po wierszach i kolumnach).

**Jak przenieść do innych silników.** Każdy silnik multimodalny powinien robić resize i normalizację w jednym przejściu na urządzeniu docelowym, czytając uint8 i pisząc gotowy tensor. Na CPU robią to biblioteki obrazu z SIMD, na GPU wystarczy prosty kernel.

**Przydatność dla unpolar.** Brak. Unpolar ocenia tekst postów.

### T15. Model i rozwiązane wagi trzymane między wywołaniami zamiast budowania ich przy każdym żądaniu

![T15: Model i rozwiązane wagi trzymane między wywołaniami zamiast budowania ich przy każdym żądaniu](cactus-compute--cactus/t15.svg)

| | |
| --- | --- |
| Kategoria | `cpu-overhead` |
| Commity | [`f72082a32059`](https://github.com/cactus-compute/cactus/commit/f72082a32059d1590dab24c19c5a0a172afcfc51) wprowadzenie: jeden agent extract na schemat, [`f3fa4ca89497`](https://github.com/cactus-compute/cactus/commit/f3fa4ca894974d3bd841d810487f254abc671c9e) wagi mowy rozwiązywane raz na proces |
| PR | [#199](https://github.com/cactus-compute/cactus/pull/199), [#211](https://github.com/cactus-compute/cactus/pull/211) |
| unpolar | **częściowa**: rozgrzany proces jest o ok. 14% szybszy; dotyczy cyklu życia modelu w handlerze |

**Problem.** `cactus.extract` budował i zamykał agenta przy każdym wywołaniu, a z dostrojonymi wagami uruchamiał też nowy proces workera. `Cactus.complete(audio=...)` tworzył nowy obiekt `Whistle` w każdej turze. Ten przy każdej konstrukcji wysyłał żądanie do Hugging Face po `config.json` i haszował archiwum 17 MB, a wszystko pod blokadą silnika.

**Mechanizm.** PR #199: słownik `_shared` trzyma jednego agenta na klucz (schemat, fakty systemowe, wagi, generacja), a między wywołaniami robi `reset()` zamiast `close()`. Przy nowym kluczu poprzedni agent jest zamykany, żeby nie trzymać dwóch modeli. Zamknięcie workera nie czeka już na odpowiedź, która przy wyjściu interpretera nie przychodzi. PR #211: tura audio używa wspólnego `Whistle` z `_shared_model(None)`, tego samego co `cactus.transcribe`, a ścieżka do wag dla workera jest zapamiętana na agencie.

**Efekt.** PR #199: „Ten tuned extractions go from 1.7 s to 0.6 s” oraz usunięcie 2 s przestoju przy wyjściu. PR #211 (silnik 4.1.4, macOS arm64, klip 5 s): tury 2 i 3 online 0,71 i 0,68 s → 0,05 s; przy niedostępnym hubie 10,1 s na turę → 0,05 s. Pierwsza tura bez zmian (0,75 s).

**Koszty i ograniczenia.** Trzymany agent zajmuje pamięć modelu. Silnik nie umie zwolnić wag, więc wspólny stan musi być pilnowany (jeden agent na klucz, zamykanie przy zmianie).

**Jak przenieść do innych silników.** W bibliotekach z prostym API typu `extract(text)` cache'uj załadowany model i kontekst po kluczu konfiguracji. Weryfikację pliku (hash, sieć) rób raz na proces, nie na wywołanie, i nigdy pod blokadą inferencji.

**Przydatność dla unpolar.** Częściowa. Rozgrzany proces jest o ok. 14% szybszy od świeżego (M27i), a karta O13 dotyczy pierwszego elementu świeżego procesu. Lekcja dla BasalRuntime: trzymać `llama_model` i kontekst w procesie handlera między elementami i nie sprawdzać integralności pliku modelu przy każdym żądaniu. Następny krok: zalogować w handlerze czas od wejścia do pierwszego `llama_decode` dla elementów 1, 2 i 10 w jednym procesie i sprawdzić, czy jakaś praca poza prefillem powtarza się co element.

### T16. Stan prefiksu (fakty systemowe i narzędzia) przywracany przy reset zamiast liczenia od nowa

![T16: Stan prefiksu (fakty systemowe i narzędzia) przywracany przy reset zamiast liczenia od nowa](cactus-compute--cactus/t16.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`366b43cd8593`](https://github.com/cactus-compute/cactus/commit/366b43cd8593fb520695c1bb89b9c3080762961b) pin silnika 3.0.1 z opisem zmiany |
| PR | — |
| unpolar | **częściowa**: 37 wspólnych tokenów na element, ale kopia stanu po prefiksie nie mieści się w marginesie iOS |

**Problem.** Agent Needle zaczyna rozmowę od prefiksu: faktów systemowych (data, środowisko) i schematów narzędzi. `reset()` między niezależnymi zapytaniami (np. pętla `extract`, T15) liczyłby ten prefiks od nowa.

**Mechanizm.** Repozytorium zawiera tylko zmianę numeru wersji silnika; opis commita to „Needle 3 engine 3.0.1: prefix state restored on reset, do-not-disturb exempt from negation”. `llms.txt` opisuje `agent.reset()` jako „rewind the conversation, keep the tools loaded”. Interpretacja: silnik zapamiętuje stan po prefiksie (KV warstw i stan konwolucji) i przy `reset()` przywraca go zamiast ponownego prefillu. Kod C++ nie jest dostępny w tej historii.

**Efekt.** Commity nie podają pomiarów.

**Koszty i ograniczenia.** Zapisany stan zajmuje pamięć przez cały czas życia agenta. Zmiana narzędzi albo faktów unieważnia zapis.

**Jak przenieść do innych silników.** W llama.cpp: osobna sekwencja z samym prefiksem, policzona raz, i `llama_memory_seq_cp` do sekwencji roboczej przed każdym zapytaniem. Dla modeli rekurencyjnych kopiuje się stan rekurencyjny, więc koszt pamięci to jedna dodatkowa kopia stanu.

**Przydatność dla unpolar.** Częściowa. Szablon, system prompt i nagłówek `State:` to 37 tokenów wspólnych dla każdego elementu (M24). Interpretacja: przy 1070–1115 ms na 256 tokenów stanu to ok. 155–160 ms z 1339 ms na element, jeśli prefill skaluje się liniowo. Unpolar już kopiuje stan elementu dla pytania (`llama_memory_seq_cp`). Stan prefiksu wymagałby trzeciej sekwencji, a stan rekurencyjny to 40,4 MB przy dwóch sekwencjach (interpretacja: ok. 20 MB na sekwencję), czyli więcej niż 11,1 MB marginesu na iOS. Zapis stanu do pamięci przez `llama_state_seq_*` jest na iOS wykluczony (PERF-08). Następny krok to pomiar na Macu (limit 730 MB): sekwencja prefiksu skopiowana przed stanem elementu, ms na element i odczyty względem zwykłego prefillu w granicy 0,01.

### T17. Wybór kernela dotprod w czasie działania w jednej binarce silnika

![T17: Wybór kernela dotprod w czasie działania w jednej binarce silnika](cactus-compute--cactus/t17.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`eb57267f713f`](https://github.com/cactus-compute/cactus/commit/eb57267f713f9bda0638ba92f7602083e85a6b62) pin silnika 2.0.1 z opisem zmiany |
| PR | — |
| unpolar | **częściowa**: odpowiada na problem karty O06, ale bez kodu do przeniesienia |

**Problem.** Jedna binarka silnika na `linux-arm64` albo `android-arm64` musi działać na rdzeniach z instrukcją SDOT (iloczyn int8 z akumulacją, ARMv8.2 dotprod) i bez niej. Build pod najsłabszy CPU traci szybkie iloczyny int8 na nowych układach.

**Mechanizm.** Opis commita: „Pin engine 2.0.1: runtime dotprod dispatch, call validator, confidence gate removed”. Repozytorium zawiera tylko zmianę `ENGINE_VERSION`. Interpretacja: silnik sprawdza cechy CPU przy starcie i wybiera kernel iloczynów int8 z SDOT albo ścieżkę zapasową; sposób wykrywania nie jest znany.

**Efekt.** Commity nie podają pomiarów.

**Koszty i ograniczenia.** Dwie wersje kerneli w binarce (rozmiar), pośrednie wywołanie przez wskaźnik funkcji.

**Jak przenieść do innych silników.** Dla silników dystrybuowanych jako jedna binarka na architekturę: kernele z instrukcjami opcjonalnymi kompilowane z atrybutem celu albo zakodowane wprost, wykrycie cech raz przy starcie, tablica wskaźników funkcji. Szczegółowy wzór z kodem jest w [raporcie MNN, T7](alibaba--mnn.md#t7-jedna-binarka-ze-wszystkimi-wariantami-isa-i-wykrywanie-cech-cpu-w-czasie-działania).

**Przydatność dla unpolar.** Częściowa. Slice iOS jest budowany z `GGML_NATIVE=OFF` i bez `GGML_CPU_ARM_ARCH` (D34 §34.5), więc ścieżki Q8_0 × Q8_0 w b12110 prawdopodobnie nie używają SDOT ani i8mm ([raport llama.cpp, T14](ggml-org--llama.cpp.md#t14-instrukcje-int8-na-arm-sdot-smmla-i8mm-i-sve-w-iloczynach-skalarnych)). Statyczny XCFramework rozszerzenia nie może ładować wariantów biblioteki, więc wybór w czasie działania musiałby być w samym kodzie kerneli. Cactus potwierdza tylko, że silnik mobilny tak robi. Zysk przyjdzie dopiero z ścieżką int8 zamiast Accelerate (karta O07), a dla dotprod, który według założenia O06 mają wszystkie dopuszczone urządzenia, wystarczy stała flaga architektury. Następny krok należy do karty O06: build z dotprod, porównanie ms na element na floor iPhonie.

### T18. Transkrypcja strumieniowa: ponowny przebieg po ogonie i zatwierdzanie słów zgodnych w dwóch przebiegach

![T18: Transkrypcja strumieniowa: ponowny przebieg po ogonie i zatwierdzanie słów zgodnych w dwóch przebiegach](cactus-compute--cactus/t18.svg)

| | |
| --- | --- |
| Kategoria | `serving-io` |
| Commity | [`4b28de73c0b7`](https://github.com/cactus-compute/cactus/commit/4b28de73c0b74ce5e2ef0550a1b2de466cc80883) wprowadzenie, [`24d5765dc2d2`](https://github.com/cactus-compute/cactus/commit/24d5765dc2d28e401be2681c6eb9b338eea942e2) transkrypcja audio dłuższego niż 30 s w oknach |
| PR | [#168](https://github.com/cactus-compute/cactus/pull/168) |
| unpolar | **brak**: unpolar nie przetwarza mowy |

**Problem.** Model mowy przetwarza okna audio, a tekst z mikrofonu ma się pojawiać na bieżąco. Transkrypcja samego nowego kawałka myli słowa na granicach, a czekanie na całe nagranie zwiększa opóźnienie.

**Mechanizm.** `Whistle.stream` podaje silnikowi kawałki 16 kHz mono (ok. 1 s) przez `needle_stream_transcribe_process`. Opis w `llms.txt`: „Every chunk re-transcribes the last seconds and commits what two passes agree on”. Wynik kawałka ma pola `text` i `words` (zatwierdzone przez ten kawałek, z czasami od początku strumienia), `pending` (niepotwierdzony ogon), `received` i `pass_ms`. Na końcu `needle_stream_transcribe_stop` oddaje ogon. Logika zgody działa w silniku, a Python tylko składa kawałki. [`24d5765dc2d2`](https://github.com/cactus-compute/cactus/commit/24d5765dc2d28e401be2681c6eb9b338eea942e2) zastępuje limit 30 s transkrypcją w oknach („one pass up to 30 s and windowed beyond it”).

**Efekt.** Commity nie podają opóźnienia ani długości okna.

**Koszty i ograniczenia.** Ogon jest liczony kilka razy, więc koszt obliczeń na sekundę audio rośnie z długością okna. Zatwierdzanie spóźnia się o jeden kawałek.

**Jak przenieść do innych silników.** Dla ASR strumieniowego: okno przesuwne nad ostatnimi sekundami, zatwierdzanie najdłuższego wspólnego prefiksu słów z dwóch kolejnych przebiegów, `pass_ms` w wyniku, żeby aplikacja widziała, czy przebieg mieści się w czasie kawałka.

**Przydatność dla unpolar.** Brak. Unpolar ocenia tekst postów i nie ma strumienia.

## Ślepe zaułki i regresje

- **Gated DeltaNet w małym modelu (2026-03-02).** [`3c885b482ff0`](https://github.com/cactus-compute/cactus/commit/3c885b482ff049ff8af66f360756f120f99046e5) zastępuje self-attention warstwą Gated DeltaNet, z rekurencją `jax.lax.scan` token po tokenie i głowa po głowie, i dodaje strided depthwise conv do skracania sekwencji. Tego samego dnia [`18ac111b92d0`](https://github.com/cactus-compute/cactus/commit/18ac111b92d0cd78bbf5d251a2e529ed8a016151) („revert gated delta net”) wraca do attention. Commity nie podają powodu. Interpretacja: skan po tokenach w JAX jest szeregowy i wolny w treningu na TPU, a model później dostaje GQA z oknem lokalnym (T7). Lekcja: liniowa attention wymaga kernela chunked, inaczej przegrywa z attention w treningu, mimo przewagi w dekodowaniu.
- **Pruning i sparsyfikacja (2026-03-01 – 2026-03-03).** [`3940814ea1a1`](https://github.com/cactus-compute/cactus/commit/3940814ea1a1e58a10737009e5eb27d03bcbb657) dodaje usuwanie najsłabszych bloków po normie L1 i sparsyfikację grup, [`6d896e1ac693`](https://github.com/cactus-compute/cactus/commit/6d896e1ac69316999f14b0737a48b0acb983870d) pruning bloków wyrównanych do grup kwantyzacji, [`7ccad3128e45`](https://github.com/cactus-compute/cactus/commit/7ccad3128e45fa45fe97cfb7781379beedacd434) sparsyfikację aktywacji. Dwa dni później „needle cleanup” usuwa pruning warstw, a w Needle 2 nie ma już żadnej sparsyfikacji. Commity nie podają powodu. Interpretacja: rzadkość bez kerneli, które ją wykorzystują, nie przyspiesza inferencji; strukturalne zmniejszanie (ladder, T4) zastąpiło ją.
- **Matryoshka po d_model → po FFN → bez FFN → ladder po głębokości.** Cięcie `d_model` ([`fd873c30dd0c`](https://github.com/cactus-compute/cactus/commit/fd873c30dd0c6084e7fbd92e7994b54b71050bce)) po 4 dniach zastąpiła Matryoshka wewnątrz FFN ([`9fbe8b484dee`](https://github.com/cactus-compute/cactus/commit/9fbe8b484dee3f99ce73765df9fe92e5fb4e8ce8)), po trzech tygodniach FFN wyłączono domyślnie ([`bc3a3ddf3767`](https://github.com/cactus-compute/cactus/commit/bc3a3ddf37672d462b6a50dae47566ec4322bb37)), a Needle 3 tnie po głębokości ([`f2710bfcf95f`](https://github.com/cactus-compute/cactus/commit/f2710bfcf95f1ad21d44d239db994ed5279dbc50)). Lekcja: oś cięcia powinna odpowiadać temu, co dominuje w koszcie i co da się wyciąć bez łamania kształtów w silniku. Głębokość zmienia tylko liczbę warstw w nagłówku (T3).
- **memoryMixer (2026-03-01).** [`e880863f96bd`](https://github.com/cactus-compute/cactus/commit/e880863f96bdfeed896aa912ed108d12be6f5d97) wprowadza encoder kompresujący sekwencję do stałej liczby slotów pamięci (MLP-Mixer na slotach); kolejne commity tego samego dnia go usuwają. Commity nie podają powodu.
- **Mixed-bit i QAT przez szum (2026-08 – 2026-09).** [`43f10729d818`](https://github.com/cactus-compute/cactus/commit/43f10729d818f3ae3cf3de5b2d7e422385877507) ma bity per tensor (`cq_mixed_params`) i trening z szumem skalibrowanym do błędu CQ (`add_cq_noise`). [`26b69669c393`](https://github.com/cactus-compute/cactus/commit/26b69669c3934815728ff1f1d5aba07dfd1ea5be) usuwa oba („removed the mixed bit handling”) i zostawia jedno W4 z QAT przez STE. Lekcja: prostsza ścieżka eksportu wygrała z bardziej elastyczną, a 2 bity przeniesiono na zamkniętą platformę.
- **Geometria w runtime → w nagłówku (2026-08-10 → 2026-08-13).** Pierwsza wersja `.cact` ukrywała strukturę modelu w binarce silnika; trzy dni później [`d638d1670f28`](https://github.com/cactus-compute/cactus/commit/d638d1670f285fcde504f41d90d8193969332d34) przeniósł geometrię do nagłówka, żeby jedna binarka uruchamiała każdą konfigurację (T3, T4).
- **Ścieżka dekodowania MLX z paddingiem.** Przed [`02a44ebbcdb8`](https://github.com/cactus-compute/cactus/commit/02a44ebbcdb8e092e236c801b5cbc90891bf8943) `__call__` i `forward_hidden` miały różne warunki wejścia do `DecodeGraph`, a cache z paddingiem kończył się błędem zamiast zwykłym forwardem (T11).

## Lekcje dla innych silników

1. **Projektuj model pod pamięć urządzenia, nie odwrotnie** (mobilne, embedded, przeglądarki). Needle liczy okno KV z budżetu bajtów (T7), trenuje z numeryką silnika (T2) i zapisuje ją w pliku (T3). Warunek: kontrola nad treningiem modelu. Dla silników uruchamiających cudze modele zostaje rachunek pamięci na pozycję zamiast flagi `n_ctx`.
2. **Licz w dziedzinie przekształconej zamiast rozpakowywać wagi** (GPU Apple, CPU ARM). Rotacja Hadamarda aktywacji raz na wejście i iloczyn na kodach (T8) usuwa bufor zdekwantyzowanych wag. Na CPU odpowiednikiem są iloczyny int8 na wagach Q8_0 z kwantyzowaną aktywacją. Warunek: format wag z ortogonalną transformacją albo blokową kwantyzacją int8.
3. **Hadamard + norma + codebook Gaussa to tani sposób na 2–4 bity** (małe modele na urządzeniach). Jedna norma FP16 na grupę 128 i wspólny codebook dają 2,125 bita na wagę (T1). Warunek: QAT albo post-training.
4. **Speculative decoding na modelach rekurencyjnych potrzebuje cofania stanu** (wszystkie silniki z Mamba lub Gated DeltaNet). Zapis stanu przed blokiem i ponowny skan przyjętego prefiksu (T9) oszczędza pamięć wobec snapshotów po każdym tokenie.
5. **Nie licz logitów, których nikt nie czyta** (wszystkie). LM head tylko dla ostatniej pozycji promptu dał 2,48–2,76× w izolowanej pracy (T10).
6. **Usuń pracę stałą na wywołanie** (biblioteki z prostym API). Cache załadowanego modelu po kluczu konfiguracji i jednorazowa weryfikacja plików dały 1,7 → 0,6 s i 0,71 → 0,05 s (T15).
7. **Jedna binarka na platformę z wyborem kernela w czasie działania** (mobilne i embedded). Pozwala używać SDOT tam, gdzie jest, bez wielu artefaktów (T17). Warunek: kernele z instrukcjami opcjonalnymi kompilowane osobno i wykrywanie cech CPU.

## Metodologia i ograniczenia

- Historia główna (`git log --first-parent`) do HEAD [`f16bf49d9692`](https://github.com/cactus-compute/cactus/commit/f16bf49d96925a636cfc296c6512a4cc7f08836f); jednostką jest commit squash albo zmergowany pull request.
- Pominięte automatycznie: 26 commitów zmieniających tylko docs, CI lub testy. Pozostałe 344 przejrzane po opisie i katalogach. Wiele commitów z lutego–kwietnia 2026 ma tytuły „updates”, więc dla nich sprawdzono też listę plików i słowa kluczowe w diffie.
- Przeczytane w całości (diff i opis PR): 30 z 37 kandydatów. Pozostałe 7 (pruning, sparsyfikacja, memoryMixer, `ladder_order`, port MLX treningu, obsługa długiego audio) przeczytane po opisie i kluczowych fragmentach diffu; wszystkie są w tabeli niżej.
- Kod natywnego silnika (`libcactus`, wcześniej `libneedle`) nie jest w historii `main`; binaria są pobierane z Hugging Face. Zmiany silnika widać tylko w commitach „Pin engine”, często bez opisu. T16 i T17 opierają się wyłącznie na takich opisach, a ich mechanizm jest oznaczony jako interpretacja.
- Historia `main` zaczyna się 2026-02-23 i nie zawiera wcześniejszego ogólnego SDK Cactus z kernelami ARM; README odsyła do pakietu `cactus-engine`. Analiza go nie obejmuje. Gałąź `legacy` (Needle 2) kończy się na [`9b9dedd72c2c`](https://github.com/cactus-compute/cactus/commit/9b9dedd72c2c52e485230f1b1c7ce317ebf34ea3), który jest w `main`.
- Needle 2 ([`43f10729d818`](https://github.com/cactus-compute/cactus/commit/43f10729d818f3ae3cf3de5b2d7e422385877507)) i runtime MLX ([`ae1a8dee4639`](https://github.com/cactus-compute/cactus/commit/ae1a8dee463912d383b49cd319f2a5cdc8690f91)) weszły do `main` jako gotowy kod w pojedynczych commitach, więc ich wewnętrzna historia rozwoju nie jest widoczna.
- Pomiary pochodzą wyłącznie z opisów PR #195, #196, #199, #211 i z README Needle 3; autor analizy niczego nie mierzył. Liczby oznaczone jako wyliczone (okno KV 3456, 25 600 parametrów Hadamard MLP, kolejność ladder) pochodzą z kodu HEAD dla domyślnej konfiguracji, która może różnić się od wysyłanego modelu.

## Wszystkie commity związane z wydajnością

| Data | Commit | Kategoria | Opis (z commita) | Technika |
| --- | --- | --- | --- | --- |
| 2026-02-28 | [`2deb4f58e55d`](https://github.com/cactus-compute/cactus/commit/2deb4f58e55dc373aacd93b1f523123e8b8db210) | `kv-cache` | GQA | T7 |
| 2026-03-01 | [`1fa0059cab2f`](https://github.com/cactus-compute/cactus/commit/1fa0059cab2f5d04b8aca7de70d1fb09273f32d0) | `quantization` | QAT | T2 |
| 2026-03-01 | [`3940814ea1a1`](https://github.com/cactus-compute/cactus/commit/3940814ea1a1e58a10737009e5eb27d03bcbb657) | `model-architecture` | pruning techniques | — |
| 2026-03-01 | [`6d896e1ac693`](https://github.com/cactus-compute/cactus/commit/6d896e1ac69316999f14b0737a48b0acb983870d) | `model-architecture` | Blocwise pruning | — |
| 2026-03-01 | [`7ccad3128e45`](https://github.com/cactus-compute/cactus/commit/7ccad3128e45fa45fe97cfb7781379beedacd434) | `model-architecture` | Sparsification | — |
| 2026-03-01 | [`a9334eeaebc4`](https://github.com/cactus-compute/cactus/commit/a9334eeaebc4923b06ae3f96e92094f0fcd6e01e) | `model-architecture` | small vocab size | — |
| 2026-03-01 | [`d3ca772ef4a2`](https://github.com/cactus-compute/cactus/commit/d3ca772ef4a26efce863cc8c261d49d281d5ae46) | `quantization` | QAT | T2 |
| 2026-03-01 | [`e880863f96bd`](https://github.com/cactus-compute/cactus/commit/e880863f96bdfeed896aa912ed108d12be6f5d97) | `model-architecture` | memoryMixer | — |
| 2026-03-02 | [`18ac111b92d0`](https://github.com/cactus-compute/cactus/commit/18ac111b92d0cd78bbf5d251a2e529ed8a016151) | `attention` | revert gated delta net | — |
| 2026-03-02 | [`3c885b482ff0`](https://github.com/cactus-compute/cactus/commit/3c885b482ff049ff8af66f360756f120f99046e5) | `attention` | strided convolution | — |
| 2026-03-02 | [`b60241b5e459`](https://github.com/cactus-compute/cactus/commit/b60241b5e45948d97ce5604276426df2b1282f42) | `model-architecture` | reduce decoder size | — |
| 2026-03-02 | [`fd873c30dd0c`](https://github.com/cactus-compute/cactus/commit/fd873c30dd0c6084e7fbd92e7994b54b71050bce) | `model-architecture` | Matryoshka export | T4 |
| 2026-03-06 | [`9fbe8b484dee`](https://github.com/cactus-compute/cactus/commit/9fbe8b484dee3f99ce73765df9fe92e5fb4e8ce8) | `model-architecture` | FFN interior matryoshka (proper MRL) (#2) | T4 |
| 2026-03-26 | [`bc3a3ddf3767`](https://github.com/cactus-compute/cactus/commit/bc3a3ddf37672d462b6a50dae47566ec4322bb37) | `model-architecture` | No FFN by default | T6 |
| 2026-03-29 | [`7bd5c2a9dd09`](https://github.com/cactus-compute/cactus/commit/7bd5c2a9dd09cc7a2d3e9023bdb621db27c1d800) | `model-architecture` | reduce decoder head | — |
| 2026-03-31 | [`6838109115c3`](https://github.com/cactus-compute/cactus/commit/6838109115c35d1ae4769cdd10edcb844aa85727) | `model-architecture` | big head, small leg | — |
| 2026-04-01 | [`cef25b02d0f5`](https://github.com/cactus-compute/cactus/commit/cef25b02d0f54273e7cf24d32a836e49c86a0392) | `quantization` | int8 support | T2 |
| 2026-08-10 | [`43f10729d818`](https://github.com/cactus-compute/cactus/commit/43f10729d818f3ae3cf3de5b2d7e422385877507) | `quantization` | Refactor project structure and update dependencies | T1, T2, T3, T5, T6, T7 |
| 2026-08-12 | [`eb57267f713f`](https://github.com/cactus-compute/cactus/commit/eb57267f713f9bda0638ba92f7602083e85a6b62) | `hardware-backends` | Pin engine 2.0.1: runtime dotprod dispatch, call validator, confidence gate removed | T17 |
| 2026-08-13 | [`d638d1670f28`](https://github.com/cactus-compute/cactus/commit/d638d1670f285fcde504f41d90d8193969332d34) | `loading-startup` | fix: improve error messaging for weight loading and update export format handling | T3 |
| 2026-09-03 | [`cd2f97642643`](https://github.com/cactus-compute/cactus/commit/cd2f97642643e70832d8c6f8d9ba998b9c168de9) | `quantization` | feat: Introduce support for multiple Needle engine generations and enhance telemetry | T2 |
| 2026-09-15 | [`d06bafb90b88`](https://github.com/cactus-compute/cactus/commit/d06bafb90b88bfe9979c7ff6e981ffc7f2abab22) | `model-architecture` | feat: add ladder_order to TransformerConfig and implement related functions | T4 |
| 2026-09-15 | [`f2710bfcf95f`](https://github.com/cactus-compute/cactus/commit/f2710bfcf95f1ad21d44d239db994ed5279dbc50) | `model-architecture` | Refactor model components and enhance functionality | T1, T2, T3, T4, T5, T7 |
| 2026-09-16 | [`26b69669c393`](https://github.com/cactus-compute/cactus/commit/26b69669c3934815728ff1f1d5aba07dfd1ea5be) | `quantization` | Refactor quantization and model loading logic; update tests for new checkpoint handling | T1, T2 |
| 2026-09-17 | [`366b43cd8593`](https://github.com/cactus-compute/cactus/commit/366b43cd8593fb520695c1bb89b9c3080762961b) | `kv-cache` | Needle 3 engine 3.0.1: prefix state restored on reset, do-not-disturb exempt from negation | T16 |
| 2026-09-17 | [`d835fb487a1a`](https://github.com/cactus-compute/cactus/commit/d835fb487a1a0ab688b110dbcd2b63b31ea246b9) | `quantization` | Needle 3 | T1, T5, T6 |
| 2026-10-05 | [`4b28de73c0b7`](https://github.com/cactus-compute/cactus/commit/4b28de73c0b74ce5e2ef0550a1b2de466cc80883) | `serving-io` | Whistle streaming (#168) | T18 |
| 2026-10-08 | [`ef3cf7543204`](https://github.com/cactus-compute/cactus/commit/ef3cf7543204d99878c0dd913a05f6a506da4be8) | `quantization` | Needle 3 MLX forward pass (#149) | T2 |
| 2026-10-09 | [`24d5765dc2d2`](https://github.com/cactus-compute/cactus/commit/24d5765dc2d28e401be2681c6eb9b338eea942e2) | `serving-io` | fix: update version to 3.2.0 and improve audio length handling in Whistle | T18 |
| 2026-11-05 | [`ee2ffc67fe0f`](https://github.com/cactus-compute/cactus/commit/ee2ffc67fe0f9537d4928e158440c7d228a63100) | `quantization` | Ship 2-bit Mirage with one inference install (#187) | T1 |
| 2026-11-07 | [`bafcf7348607`](https://github.com/cactus-compute/cactus/commit/bafcf7348607c89f30ff9fde8e59d20b76baa86f) | `cpu-overhead` | Add cactus.set_threads and release 4.1.0 | — |
| 2026-11-11 | [`ae1a8dee4639`](https://github.com/cactus-compute/cactus/commit/ae1a8dee463912d383b49cd319f2a5cdc8690f91) | `kernels` | Ship Cactus MLX inference in cactus-compute 4.2 (#191) | T8, T9, T11, T12, T13 |
| 2026-11-14 | [`44f8e0ec1ec7`](https://github.com/cactus-compute/cactus/commit/44f8e0ec1ec71dddf028e7c37635cce01b3cdcc5) | `kernels` | Resize MLX vision inputs in one Metal pass (#195) | T14 |
| 2026-11-15 | [`02a44ebbcdb8`](https://github.com/cactus-compute/cactus/commit/02a44ebbcdb8e092e236c801b5cbc90891bf8943) | `graphs-compilation` | Fix CQModel cache checks and defaults (#197) | T9, T11 |
| 2026-11-15 | [`74a3e4431b88`](https://github.com/cactus-compute/cactus/commit/74a3e4431b88a0f5f8e0608cb0578d17f3139848) | `sampling-output` | Avoid redundant MTP prefill work (#196) | T9, T10 |
| 2026-11-16 | [`f72082a32059`](https://github.com/cactus-compute/cactus/commit/f72082a32059d1590dab24c19c5a0a172afcfc51) | `cpu-overhead` | Reuse the extract agent across calls (#199) | T15 |
| 2026-11-29 | [`f3fa4ca89497`](https://github.com/cactus-compute/cactus/commit/f3fa4ca894974d3bd841d810487f254abc671c9e) | `loading-startup` | Resolve the speech model once for audio turns (#211) | T15 |
