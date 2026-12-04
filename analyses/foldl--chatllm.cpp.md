# ChatLLM.cpp: optymalizacje inference w historii commitów

| | |
| --- | --- |
| Repozytorium | [foldl/chatllm.cpp](https://github.com/foldl/chatllm.cpp) |
| Kategoria w katalogu | Lokalne inference na CPU i GPU |
| Przeanalizowany HEAD | [`1898550e5b73`](https://github.com/foldl/chatllm.cpp/commit/1898550e5b732a960f501cff3e748f536c6b6633) z 2026-11-29 |
| Historia | 2023-12-02 – 2026-11-29: 828 commitów w historii głównej (first-parent) |
| Przegląd | 745 przejrzanych po opisie, 83 pominiętych automatycznie (tylko docs, CI, testy), 94 związanych z wydajnością (w tym 1 commit tylko z docs), 94 przeczytanych w całości (13 synchronizacji ggml tylko w części należącej do ChatLLM) |
| Data analizy | 2026-12-04 |

## Najważniejsze wnioski

- ChatLLM.cpp to praca głównie jednego autora (foldl), który dodaje kolejne rodziny modeli na vendorowanym ggml. Optymalizacje to w większości dopasowanie ggml do potrzeb modeli, a nie własne kernele. Chodzi o rozmieszczanie warstw na urządzeniach ([T1. Rozmieszczanie warstw na urządzeniach: scheduler ggml i alokator na warstwę](#t1-rozmieszczanie-warstw-na-urządzeniach-scheduler-ggml-i-alokator-na-warstwę)), układy KV cache (T4, T5, T6, T8) i własne grafy dla nowych architektur. Żaden commit, PR ani dokument nie podaje pomiaru; jedyne zdania o szybkości są jakościowe.
- Najnowsza optymalizacja jest też najważniejsza dla unpolar: chunked prefill Gated DeltaNet w Qwen3.5 ([T2. Chunked prefill Gated DeltaNet w Qwen3.5](#t2-chunked-prefill-gated-deltanet-w-qwen35)). Liczy prefill blokami po 64 tokeny, mnożeniami macierzy, zamiast pętli po tokenach. W llama.cpp b12110, na której stoi unpolar, taka ścieżka istnieje (`build_delta_net_chunking`). Mimo to llama.cpp zawsze wybiera fuzowany operator, a ten liczy na CPU token po tokenie.
- ChatLLM trzyma stan rekurencyjny Gated DeltaNet w F16 ([T7. Stan rekurencyjny Gated DeltaNet w F16](#t7-stan-rekurencyjny-gated-deltanet-w-f16)). W unpolar stan rekurencyjny zajmuje 40,4 MB budżetu iOS; F16 zdjęłoby z tego ok. 18,9 MB (interpretacja). Port wymaga jednak zmian w llama.cpp, a budżet dokładności 0,01 jest prawie wyczerpany.
- KV cache dla sliding-window attention przeszedł trzy wersje ([T4. Sliding-window KV cache: od Ring i Full do Partial cache](#t4-sliding-window-kv-cache-od-ring-i-full-do-partial-cache)):
  - naiwny ring buffer, który co token zbierał całe okno;
  - pełny cache, który zajmował pamięć na cały `max_length`;
  - obecny Partial cache: W + 512 wierszy z rzadkim przesuwaniem.

  Ceną poprawności jest prefill po jednym tokenie w wielu modelach z SWA ([T3. Prefill w porcjach z rezerwacją bufora na najgorszy przypadek](#t3-prefill-w-porcjach-z-rezerwacją-bufora-na-najgorszy-przypadek)).
- Łatki ChatLLM w vendorowanym ggml przepadają przy synchronizacjach z llama.cpp. Przykłady: `ggml_rope_multi_inplace` trzeba było przywrócić ([`b0ef6608fc42`](https://github.com/foldl/chatllm.cpp/commit/b0ef6608fc42c799b083789a404c4d05e0532151)), rejestrację urządzeń RPC też ([`1c6a0677f7ea`](https://github.com/foldl/chatllm.cpp/commit/1c6a0677f7eac259574523242f41c7c386b1fc68)), a ładowanie tensorów po stronie serwera RPC zniknęło na dobre ([T17. Rozproszona inferencja przez RPC z kompresją LZ4](#t17-rozproszona-inferencja-przez-rpc-z-kompresją-lz4)).
- Dla unpolar: częściowo pasują T2, T5 i T7. Pozostałe techniki dotyczą GPU, MoE, SWA, MLA, RPC, konwertera albo generowania tokenów.

## Architektura w skrócie

ChatLLM.cpp to silnik inference w C++ dla ponad stu rodzin modeli: LLM, embedding, reranker, VLM, ASR i TTS. Kod jest podzielony tak:

- **Klocki modeli** są w `src/layers.h` i `src/layers.cpp`: warstwy uwagi, MLP, MoE, normalizacje, RoPE i KV cache jako klasy C++.
- **Modele** to 105 plików w `models/`, po jednym na rodzinę.
- **Pętla generowania** jest w `src/models.cpp`.
- **Rozmieszczenie na urządzeniach** jest w `src/backend.cpp`.
- **Ładowanie i tokenizer** są w `src/chat.cpp` i `src/tokenizer.cpp`.
- **ggml** jest vendorowane w `ggml/` od 2024-05-29 ([`7137693c3c32`](https://github.com/foldl/chatllm.cpp/commit/7137693c3c32ab1f9d0fa38027e617152db18df9)). Wcześniej było submodułem. Katalog jest ręcznie synchronizowany z wersjami llama.cpp (13 synchronizacji, ostatnia [`5528308acbae`](https://github.com/foldl/chatllm.cpp/commit/5528308acbaea6b0193db2bdbe2fc54eb0a0fdb1) z 2026-10-04). Zawiera wszystkie backendy ggml: CPU, CUDA, Vulkan, Metal, RPC i inne.
- **Format modeli:** modele konwertuje offline `convert.py` do własnego formatu GGML, a od 2025-03 GGMM, nie do GGUF.

Hot path wygląda tak:

1. `generate()` dzieli prompt na porcje `--batch_size`, domyślnie 4096 ([T3. Prefill w porcjach z rezerwacją bufora na najgorszy przypadek](#t3-prefill-w-porcjach-z-rezerwacją-bufora-na-najgorszy-przypadek)).
2. Każda porcja to osobne `run_model`: budowa grafu ggml, `ggml_backend_sched_alloc_graph`, zapis wejść, `ggml_backend_sched_graph_compute_async` i odczyt logitów.
3. Decode to ta sama ścieżka z jednym tokenem.

Wątki CPU:

- liczba domyślna pochodzi z heurystyki `get_num_physical_cores`: przy co najwyżej 4 wątkach sprzętowych wszystkie, powyżej połowa;
- od 2024-12 build domyślnie włącza ścieżkę llamafile sgemm dla mnożeń macierzy na CPU ([`f87e5cc35e27`](https://github.com/foldl/chatllm.cpp/commit/f87e5cc35e2794bdc0b5f290b38d2d7c4e8eb65b)).

Narzędzie pomiarowe:

- od 2024-05 program wypisuje `timings: prompt eval time = ... ms / ... tokens ( ... ms per token, ... tokens per second)` dla prefillu i generowania ([`530afdf6a284`](https://github.com/foldl/chatllm.cpp/commit/530afdf6a284d316372f1b0301ec2254cf43e0bf));
- historia nie zawiera jednak żadnych wyników z tego narzędzia.

Do 2024-08 silnik działał tylko na CPU, ze stałymi arenami pamięci w każdym modelu. GPU (najpierw Vulkan, „sometimes”) doszło między 2024-08 a 2025-02.

## Przydatność dla unpolar

| Technika | Ocena | Dlaczego |
| --- | --- | --- |
| [T1. Rozmieszczanie warstw na urządzeniach: scheduler ggml i alokator na warstwę](#t1-rozmieszczanie-warstw-na-urządzeniach-scheduler-ggml-i-alokator-na-warstwę) | brak | iOS liczy tylko na CPU, a Mac trzyma wszystkie warstwy na Metal; nie ma czego dzielić między urządzenia |
| [T2. Chunked prefill Gated DeltaNet w Qwen3.5](#t2-chunked-prefill-gated-deltanet-w-qwen35) | częściowa | dotyczy dokładnie prefillu 18 warstw Gated DeltaNet; llama.cpp b12110 ma tę ścieżkę, ale zawsze wybiera fuzowany operator liczący po tokenach; zysk niezmierzony |
| [T3. Prefill w porcjach z rezerwacją bufora na najgorszy przypadek](#t3-prefill-w-porcjach-z-rezerwacją-bufora-na-najgorszy-przypadek) | brak | llama.cpp ma już `n_batch` i `n_ubatch` z rezerwacją bufora, a unpolar wybrał `n_ubatch` 64 lub 128 pomiarem (M27i) |
| [T4. Sliding-window KV cache: od Ring i Full do Partial cache](#t4-sliding-window-kv-cache-od-ring-i-full-do-partial-cache) | brak | `qwen35` nie ma sliding window; 6 warstw uwagi ma pełny kontekst |
| [T5. Wybór typu KV cache i kwantyzacja samego K](#t5-wybór-typu-kv-cache-i-kwantyzacja-samego-k) | częściowa | KV cache to 12,6 MB w 6 warstwach uwagi; K w Q8_0 daje ok. 3 MB, K i V ok. 6 MB marginesu, jeśli dryf zmieści się w 0,01 |
| [T6. Flash attention z drugim układem V w cache](#t6-flash-attention-z-drugim-układem-v-w-cache) | brak | ten sam operator `ggml_flash_attn_ext` jest w llama.cpp, które samo rozstrzyga flash attention |
| [T7. Stan rekurencyjny Gated DeltaNet w F16](#t7-stan-rekurencyjny-gated-deltanet-w-f16) | częściowa | stan rekurencyjny to 40,4 MB z 130 MB; F16 zdjęłoby ok. 18,9 MB, ale typ jest w llama.cpp na sztywno F32, a budżet dokładności jest prawie zużyty |
| [T8. Tryb pamięci MLA: w cache tylko latent](#t8-tryb-pamięci-mla-w-cache-tylko-latent) | brak | `qwen35` nie ma MLA |
| [T9. Modele bez KV cache: embedding, reranker i współdzielone KV](#t9-modele-bez-kv-cache-embedding-reranker-i-współdzielone-kv) | brak | unpolar potrzebuje cache: pytanie startuje z kopii stanu elementu (`llama_memory_seq_cp`) |
| [T10. MoE na złożonych wagach ekspertów jednym mul_mat_id](#t10-moe-na-złożonych-wagach-ekspertów-jednym-mul_mat_id) | brak | model gęsty, bez ekspertów |
| [T11. Eksperci MoE na CPU](#t11-eksperci-moe-na-cpu) | brak | model gęsty, bez ekspertów |
| [T12. Ładowanie wag przez fread do buforów backendu zamiast mmap](#t12-ładowanie-wag-przez-fread-do-buforów-backendu-zamiast-mmap) | brak | odwrotny kierunek: unpolar wymaga zmapowanych wag (1,0 MB w budżecie iOS) |
| [T13. Re-kwantyzacja wag przy ładowaniu](#t13-re-kwantyzacja-wag-przy-ładowaniu) | brak | tylko Q8_0, bez konwersji wag w pamięci |
| [T14. Kwantyzacja Q4_K i Q4_1 w konwerterze](#t14-kwantyzacja-q4_k-i-q4_1-w-konwerterze) | brak | kwantyzacja offline do typów poniżej Q8_0, zakazanych w unpolar |
| [T15. Custom ops: wielowątkowość i zamiana na operatory wbudowane](#t15-custom-ops-wielowątkowość-i-zamiana-na-operatory-wbudowane) | brak | graf `qwen35` w llama.cpp używa operatorów wbudowanych |
| [T16. Przedłużanie kontekstu i zapis sesji KV](#t16-przedłużanie-kontekstu-i-zapis-sesji-kv) | brak | jeden element na wywołanie mieści się w `n_ctx`; zapis stanu sekwencji na iOS jest wykluczony (PERF-08) |
| [T17. Rozproszona inferencja przez RPC z kompresją LZ4](#t17-rozproszona-inferencja-przez-rpc-z-kompresją-lz4) | brak | inference poza urządzeniem jest wykluczone (REQ-LOCAL-INFERENCE) |
| [T18. Multi-token prediction bez weryfikacji](#t18-multi-token-prediction-bez-weryfikacji) | brak | unpolar niczego nie generuje |
| [T19. Wyszukiwanie special tokenów drzewem prefiksowym](#t19-wyszukiwanie-special-tokenów-drzewem-prefiksowym) | brak | tokenizacja należy do llama.cpp; special tokenów w `pico-t` jest mało, a ich wyszukiwanie nie jest znanym kosztem |

## Oś czasu optymalizacji

- **2023-12 – 2024-05: tylko CPU, ggml jako submoduł.**
  - Od pierwszego commita ([`1de3b83864e5`](https://github.com/foldl/chatllm.cpp/commit/1de3b83864e5d07ca742eb95759cd12ed52b3143)) KV cache jest w F16, a pełny kontekst kończy się restartem. Strategię `shift` dodano trzy dni później ([`28c26543fe5b`](https://github.com/foldl/chatllm.cpp/commit/28c26543fe5bf9a26f4cdaf9cad7d9b467e5cc15)).
  - Sliding-window attention: najpierw Ring cache ([`e332c395a755`](https://github.com/foldl/chatllm.cpp/commit/e332c395a75521e2d613ed7e08b9d7a7788e3226)), potem Full cache ([`72de787e020e`](https://github.com/foldl/chatllm.cpp/commit/72de787e020e7fa9bad95c67bc03cc74e3ace6ac)), a od 2024-03 Partial cache jako domyślny ([`94959ec5ca74`](https://github.com/foldl/chatllm.cpp/commit/94959ec5ca74487b7c484d977723b1993a8236f0)).
  - Próba szybszego prefillu dla SWA została wycofana ([`60b75a3b613d`](https://github.com/foldl/chatllm.cpp/commit/60b75a3b613d885ec5b732e6e188fd9e6c1f9116)).
  - Statystyki czasu doszły w [`530afdf6a284`](https://github.com/foldl/chatllm.cpp/commit/530afdf6a284d316372f1b0301ec2254cf43e0bf).
  - Tryb pamięci MLA jako martwy kod ([`aa19f6d51e1d`](https://github.com/foldl/chatllm.cpp/commit/aa19f6d51e1dc92c16abc077cce292eb5e05ad43)).
  - Fork ggml ([`7137693c3c32`](https://github.com/foldl/chatllm.cpp/commit/7137693c3c32ab1f9d0fa38027e617152db18df9)).
- **2024-06 – 2024-08: fundamenty pod GPU.**
  - Zapis sesji KV ([`30dad89c822a`](https://github.com/foldl/chatllm.cpp/commit/30dad89c822a7c7523a4b71a3db755c81ca4cb9f)).
  - Loader bez `mmap` ([`f155e6cba2da`](https://github.com/foldl/chatllm.cpp/commit/f155e6cba2dac3d5d8f6f9008b7af3df2d58c565)).
  - MoE na `ggml_mul_mat_id` ([`3abf7d2c2447`](https://github.com/foldl/chatllm.cpp/commit/3abf7d2c2447f2e9e7bf696c652abb907a398461)).
  - Multi-token prediction ([`edcc30625bce`](https://github.com/foldl/chatllm.cpp/commit/edcc30625bcec6f8c2acc016ec85cf1b5e5e4df8)).
  - Scalenie gałęzi `gpu` z backend schedulerem ggml ([`c45c7e13895a`](https://github.com/foldl/chatllm.cpp/commit/c45c7e13895a0f3768f3815476651cc46120599c)).
- **2024-12 – 2025-03: GPU i rozproszenie.**
  - Vulkan ([`f87e5cc35e27`](https://github.com/foldl/chatllm.cpp/commit/f87e5cc35e2794bdc0b5f290b38d2d7c4e8eb65b), [`70a6170287aa`](https://github.com/foldl/chatllm.cpp/commit/70a6170287aaf92f485d0341fab51f265ebd1c7a)) i epilog na GPU ([`533d402f9043`](https://github.com/foldl/chatllm.cpp/commit/533d402f9043013f43746ea0eda7b6b7f7d5dc5b)).
  - Zamiana custom ops na wbudowane ([`069307c7872d`](https://github.com/foldl/chatllm.cpp/commit/069307c7872da9537f02f07fb6709759008245fc), [`d0431e2d1962`](https://github.com/foldl/chatllm.cpp/commit/d0431e2d1962715c15393359917720a59729fb2c)).
  - MoE na CPU ([`7fd47f10aa46`](https://github.com/foldl/chatllm.cpp/commit/7fd47f10aa46a8943ec107f125c18ea5f97000ae)).
  - RPC z LZ4 ([`2b0819c7fe5b`](https://github.com/foldl/chatllm.cpp/commit/2b0819c7fe5bb564f11bd9662e946dc809cb0d83), [`4fcaf499475f`](https://github.com/foldl/chatllm.cpp/commit/4fcaf499475f3274496c83bcddd6542a97a546ff)).
  - Wybór typu cache ([`44e85e384d63`](https://github.com/foldl/chatllm.cpp/commit/44e85e384d6386b3b8bc85950b7d97fd8b694c25)) i `--batch_size` ([`ed24cd5361c5`](https://github.com/foldl/chatllm.cpp/commit/ed24cd5361c5986c9654628a5b0a4d5853c58f88)).
- **2025-05 – 2025-07: kwantyzacja.**
  - `--re_quantize` ([`537b4159f7a8`](https://github.com/foldl/chatllm.cpp/commit/537b4159f7a88ab516fd575270d96996125d4c6c)).
  - Pierwsze Q4_K w konwerterze ([`de5634d8805d`](https://github.com/foldl/chatllm.cpp/commit/de5634d8805d7860f77c7fb77e63716d216f67bf)).
  - Kwantyzacja K w cache ([`884921b39aba`](https://github.com/foldl/chatllm.cpp/commit/884921b39aba82c13d5ebd24a29e830f1677729c)) z wolnym Vulkanem ([`d399b08e794b`](https://github.com/foldl/chatllm.cpp/commit/d399b08e794b63c138270959e05628dd9bee2eea)).
  - Trie dla special tokenów ([`79a56856abc8`](https://github.com/foldl/chatllm.cpp/commit/79a56856abc803d85265fd0abd9635114da77e4e)).
  - Synchronizacja [`83ade88f40b0`](https://github.com/foldl/chatllm.cpp/commit/83ade88f40b07131ab64f441b41e8503062b7ab7) gubi trzy lokalne łatki ggml.
- **2025-12 – 2026-04: nowe architektury.**
  - Modele bez KV cache ([`64cf82e3ce8c`](https://github.com/foldl/chatllm.cpp/commit/64cf82e3ce8ceb3d4c9f0eff70f4c58574d668e2)).
  - Qwen3.5 z rekurencyjnym prefillem po 5, potem 9 tokenów ([`4b50c4c0bd8f`](https://github.com/foldl/chatllm.cpp/commit/4b50c4c0bd8f37f136f15ea2ff938bdd6c82a2fd), [`00700c954668`](https://github.com/foldl/chatllm.cpp/commit/00700c9546680e5ceda0cb214f79d8c7c6c54c06)).
  - Stan F16 i `-Os` ([`4eeb4560a3fc`](https://github.com/foldl/chatllm.cpp/commit/4eeb4560a3fc3836645859aadb1eb0f8f8e73b99)).
  - Flash attention ([`cb9b44499fad`](https://github.com/foldl/chatllm.cpp/commit/cb9b44499fadf65ac8b491052e2eeb8fe867e673)).
  - Porządki w SWA ([`5b797e5e3fd1`](https://github.com/foldl/chatllm.cpp/commit/5b797e5e3fd11c2e8c014a340c80f3cf50b1cd70)).
- **2026-05 – 2026-11: konwerter i Gated DeltaNet.**
  - Przepisane Q4_K w `convert.py` ([`cfc43efc2d46`](https://github.com/foldl/chatllm.cpp/commit/cfc43efc2d46383d713b428c2df5a7855cc61be1) – [`ef4400526335`](https://github.com/foldl/chatllm.cpp/commit/ef4400526335e3309cd47f03e9602a21ed66e56f)).
  - Chunked prefill Qwen3.5 ([`c33592b14ef5`](https://github.com/foldl/chatllm.cpp/commit/c33592b14ef52c299c03a661d339433d5dee7104), [`45bd9d8c5b85`](https://github.com/foldl/chatllm.cpp/commit/45bd9d8c5b8541c9623691d855ee7c9bec5889aa)).
  - Po 2026-10-11 brak zmian wydajności; reszta to nowe modele.

## Techniki

### T1. Rozmieszczanie warstw na urządzeniach: scheduler ggml i alokator na warstwę

![T1: Rozmieszczanie warstw na urządzeniach: scheduler ggml i alokator na warstwę](foldl--chatllm.cpp/t1.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`c45c7e13895a`](https://github.com/foldl/chatllm.cpp/commit/c45c7e13895a0f3768f3815476651cc46120599c) scalenie gałęzi `gpu`: backend scheduler i alokatory na warstwę, [`f87e5cc35e27`](https://github.com/foldl/chatllm.cpp/commit/f87e5cc35e2794bdc0b5f290b38d2d7c4e8eb65b) Vulkan, bufory `Dedicated`/`Shared`, „faked” warstwa CPU, [`70a6170287aa`](https://github.com/foldl/chatllm.cpp/commit/70a6170287aaf92f485d0341fab51f265ebd1c7a) RMSNorm bez in-place, wycięcie ostatniego tokenu przed epilogiem, [`b53c899381b9`](https://github.com/foldl/chatllm.cpp/commit/b53c899381b999503b3a7f74be39b17f076e0f24) stałe RoPE osobno w każdej warstwie, [`533d402f9043`](https://github.com/foldl/chatllm.cpp/commit/533d402f9043013f43746ea0eda7b6b7f7d5dc5b) epilog na GPU, [`8e2c90b541e3`](https://github.com/foldl/chatllm.cpp/commit/8e2c90b541e3551c6fd32930765b7ee8ca59cfde) słowa `prolog` i `epilog` w `-ngl`, [`66297430c57b`](https://github.com/foldl/chatllm.cpp/commit/66297430c57b8fb1cfd3de48ed6cfcf898048446) widoki bez przypinania do backendu, [`0561d5196dfd`](https://github.com/foldl/chatllm.cpp/commit/0561d5196dfd3d1af1e424971efe82f40b80ec10) API rejestru urządzeń, [`f4fe730b2520`](https://github.com/foldl/chatllm.cpp/commit/f4fe730b2520e63edfea0732e2b55759673d1038) `-mgl` dla każdego modelu osobno, [`4c026647ca64`](https://github.com/foldl/chatllm.cpp/commit/4c026647ca64af3f18e6dfe30219000aac2317ae) „avoid in-place operations” |
| PR | Brak (commity bezpośrednio na `master`) |
| unpolar | **brak**: iOS liczy tylko na CPU, a Mac trzyma wszystkie warstwy na Metal |

**Problem.**
- Do 2024-08 każdy model rezerwował stałe areny pamięci CPU (`MEM_SIZE`, `SCRATCH_SIZE`, np. `MEM_SIZE = 1812ull * 1024 * 1024` w `models/adept.cpp`) i liczył graf przez `ggml_graph_compute_with_ctx`.
- Nie było sposobu, żeby część warstw trzymać i liczyć na GPU.

**Mechanizm.**
- `BackendContext::init` tworzy backend dla każdego wpisu `-ngl` w podanej kolejności i dodaje CPU jako ostatni.
- `LayerAllocatorManager` tworzy jeden `LayerBufAllocator` na warstwę: pierwsze `n_layers` warstw dostaje typ bufora pierwszego urządzenia, następne kolejnego, resztę CPU.
- Pseudo-warstwy:
  - `Prolog` to embedding;
  - `Epilog` to końcowa normalizacja i `lm_head`;
  - ostatnia, „faked” warstwa CPU to miejsce dla wszystkiego, co ma zostać na hoście.
- Przed tworzeniem wag warstwy kod modelu woła `ctx->move_to_layer(i)`. Dlatego wagi i KV cache warstwy trafiają do bufora jej urządzenia (`allocator->alloc(layer->get_cache_size(), ...)` w `src/models.cpp`).
- Składnia (docs/gpu.md): „The full format of `-ngl` is `-ngl [id:]layer_specs[;id:layer_specs]..`” oraz „`-ngl all`: equivalent to `-ngl 99999,prolog,epilog`”.
- Obliczenia prowadzi `ggml_backend_sched` (w HEAD `parallel = false`, `op_offload = false`). Kopiuje aktywacje na granicach urządzeń.
- Trzy poprawki z 2024-12 i 2025-02 pilnują, żeby nic nie pisało do bufora innego urządzenia:
  - `RMSNorm` i `LayerNorm` liczą bez in-place;
  - każda warstwa ma własny tensor `freq_factors` dla RoPE zamiast jednego wspólnego;
  - widok ostatniego tokenu jest wycinany przed przejściem do epilogu, więc przez granicę idzie jeden wiersz zamiast `qlen`.
- Przypinanie każdej operacji do backendu warstwy dodano w [`70a6170287aa`](https://github.com/foldl/chatllm.cpp/commit/70a6170287aaf92f485d0341fab51f265ebd1c7a) i wyłączono przy synchronizacji [`338c65ffe848`](https://github.com/foldl/chatllm.cpp/commit/338c65ffe84828a4b519c58d3d0ade831625fe0c); w HEAD przypinane są tylko tensory-liście.

**Efekt.** Commity i PR nie podają pomiarów. Interpretacja: epilog na GPU przenosi `lm_head`, zwykle największe mnożenie w decode, a embedding (`get_rows`) może zostać tani na CPU.

**Koszty i ograniczenia.**
- Podział tylko po warstwach. W scalonej gałęzi `SplitMethod::Row` ma komentarz „TODO: WIP. I can't figure out a _simple_ way for this yet.”
- Przydział według liczby warstw, a nie bajtów.
- Znany problem z docs: „Models with `tie_word_embeddings = true`; Ensure `Prolog` and `Epilog` layers are on the same device.”
- Interpretacja z kodu (niesprawdzona uruchomieniem):
  - ChatLLM nie oznacza buforów wag jako `GGML_BACKEND_BUFFER_USAGE_WEIGHTS`, więc reguła schedulera „operacja tam, gdzie wagi” nie działa i przydział operacji zależy od rozszerzania z tensorów-liści;
  - graf jest budowany od nowa w każdym kroku.

**Jak przenieść do innych silników.**
- Dotyczy silników na ggml z wieloma urządzeniami.
- Wagi i KV cache przydzielać per warstwa przez alokator urządzenia.
- Embedding i `lm_head` traktować jako osobne, umieszczalne pseudo-warstwy.
- Wycinać ostatni token przed głowicą.
- Unikać operacji in-place na tensorach, które mogą przejść między urządzeniami.
- Oznaczać bufory wag jako `USAGE_WEIGHTS`, żeby scheduler mógł z tego korzystać.

**Przydatność dla unpolar.** Brak.
- Na iOS jest jedno urządzenie, CPU (`GGML_METAL=OFF`).
- Na Macu wszystkie warstwy i KV cache są na GPU.
- Podział warstw nie ma tu zastosowania.

### T2. Chunked prefill Gated DeltaNet w Qwen3.5

![T2: Chunked prefill Gated DeltaNet w Qwen3.5](foldl--chatllm.cpp/t2.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`4b50c4c0bd8f`](https://github.com/foldl/chatllm.cpp/commit/4b50c4c0bd8f37f136f15ea2ff938bdd6c82a2fd) pierwsza wersja: rekurencja w grafie, porcja 5 tokenów, [`00700c954668`](https://github.com/foldl/chatllm.cpp/commit/00700c9546680e5ceda0cb214f79d8c7c6c54c06) porcja 9 tokenów, [`c33592b14ef5`](https://github.com/foldl/chatllm.cpp/commit/c33592b14ef52c299c03a661d339433d5dee7104) wprowadzenie `chunk_gated_delta_rule`, [`45bd9d8c5b85`](https://github.com/foldl/chatllm.cpp/commit/45bd9d8c5b8541c9623691d855ee7c9bec5889aa) mniej kopii `cont`, usunięcie limitu 9 tokenów |
| PR | Brak (commity bezpośrednio na `master`) |
| unpolar | **częściowa**: dotyczy dokładnie prefillu 18 z 24 warstw `qwen35`, ale llama.cpp b12110 zawsze wybiera fuzowany operator liczący po tokenach; zysk wersji blokowej trzeba zmierzyć |

**Problem.**
- Gated DeltaNet to linear attention z rekurencyjnym stanem S, czyli macierzą `head_v_dim × head_k_dim` na głowę. Dla każdego tokenu `S ← S·e^g`, `δ = β(v − Sᵀk)`, `S ← S + kδᵀ`, `o = Sᵀq`.
- Pierwsza implementacja ChatLLM ([`4b50c4c0bd8f`](https://github.com/foldl/chatllm.cpp/commit/4b50c4c0bd8f37f136f15ea2ff938bdd6c82a2fd), 2026-03-06) rozwijała tę pętlę wewnątrz grafu ggml (`recurrent_gated_delta_rule`): każdy token prompta dokładał kilkanaście węzłów na warstwę.
- Model ustawiał na sztywno `batch_input = 5`, a trzy dni później `batch_input = 9` ([`00700c954668`](https://github.com/foldl/chatllm.cpp/commit/00700c9546680e5ceda0cb214f79d8c7c6c54c06)). Prompt szedł więc porcjami po 9 tokenów zamiast domyślnych 4096.
- Interpretacja: limit chronił przed przekroczeniem `GRAPH_SIZE` i długim grafem; commity nie podają powodu.

**Mechanizm.**
- `chunk_gated_delta_rule` (`models/qwen3_5.cpp`, [`c33592b14ef5`](https://github.com/foldl/chatllm.cpp/commit/c33592b14ef52c299c03a661d339433d5dee7104), 2026-10-07) działa dla `qlen > 1`. Kroki:
  1. normalizuje `q` i `k` (L2) i dopełnia sekwencję do wielokrotności 64 (`ggml::pad`);
  2. liczy `k_β = k·β`, `v_β = v·β` oraz skumulowane bramki `g` (`ggml_cumsum`);
  3. w bloku buduje dolnotrójkątną macierz `A = −(k_β·kᵀ) ⊙ exp(g_i − g_j)` (`ggml_tri`);
  4. odwraca `I + A` podstawieniem w przód: pętla 63 kroków na widokach wierszy z `add_inplace`;
  5. liczy `v_β` i `k_cum_decay` po korekcie.
- Potem dla każdego bloku `i`:
  - `v_new = v_i − k_cum_decay_i·S`;
  - wyjście `o = (q_i ⊙ e^{g_i})·S + ((q_i·k_iᵀ) ⊙ D_i)·v_new`;
  - stan `S ← S·e^{g_last} + (k_i ⊙ e^{g_last − g_i})ᵀ·v_new`.
- Prawie cała praca to `ggml::mul_mat`. Stan jest przenoszony tylko między blokami. Decode (`qlen == 1`) zostaje rekurencyjny.
- Commit bazowy ma w opisie „TODO: eliminate `mm`”. Pomocnicza lambda `mm` zawsze robiła `cont(transpose(...))` obu argumentów.
- [`45bd9d8c5b85`](https://github.com/foldl/chatllm.cpp/commit/45bd9d8c5b8541c9623691d855ee7c9bec5889aa) (2026-10-11, „optimize qwen3.5 chunk processing”):
  - woła `ggml::mul_mat` wprost, z odwróconą kolejnością argumentów zgodną z semantyką ggml (`mul_mat(a, b) = b·aᵀ`);
  - materializuje `last_state_tr` i `v_new_tr` raz na blok i używa każdego dwa razy;
  - usuwa `batch_input = 9`.
- Interpretacja: nazwy zmiennych (`decay_mask`, `k_cum_decay`, `v_prime`, `attn_inter`) odpowiadają referencyjnej funkcji `torch_chunk_gated_delta_rule` z transformers.

**Efekt.** Commity i PR nie podają pomiarów. Fakt z kodu: po [`45bd9d8c5b85`](https://github.com/foldl/chatllm.cpp/commit/45bd9d8c5b8541c9623691d855ee7c9bec5889aa) prefill Qwen3.5 idzie porcjami `--batch_size` (domyślnie 4096) zamiast po 9 tokenów.

**Koszty i ograniczenia.**
- Dopełnienie do 64 marnuje do 63 tokenów pracy w ostatnim bloku.
- Pośrednie macierze 64×64 są liczone na blok i głowę.
- Pętla podstawienia dokłada kilkaset węzłów grafu na warstwę.
- ChatLLM nie używa `ggml_solve_tri` ani fuzowanego `ggml_gated_delta_net`. Oba ma w vendorowanym ggml, operator fuzowany od synchronizacji [`f82477b50825`](https://github.com/foldl/chatllm.cpp/commit/f82477b50825d30cb20102826ed1cae33fa26655) (2026-03-09).
- Kolejność sumowania różni się od rekurencji, więc wyniki różnią się w granicach błędu zmiennoprzecinkowego (interpretacja).

**Jak przenieść do innych silników.**
- Silnik z linear attention (Gated DeltaNet, Mamba-2, RWKV-7) może mieć obie ścieżki:
  - rekurencyjną dla decode;
  - blokową dla prefillu.
- Którą ścieżkę wybrać, trzeba zmierzyć osobno dla każdego backendu i rozmiaru porcji. Na CPU forma blokowa zamienia operacje wektorowe na GEMM.
- Przy porcji 64 tokeny każda porcja to dokładnie jeden blok, więc znika pętla po blokach i stan przechodzi raz.

**Przydatność dla unpolar.** Częściowa. Fakty z llama.cpp b12110:
- `llm_build_delta_net_base::build_delta_net` wybiera `build_delta_net_fused`, gdy `cparams.fused_gdn_ch` jest prawdą, a w przeciwnym razie `build_delta_net_chunking` z blokiem 64 i `ggml_solve_tri` ([delta-net-base.cpp](https://github.com/ggml-org/llama.cpp/blob/b12110/src/models/delta-net-base.cpp)).
- `llama-context.cpp` ustawia `cparams.fused_gdn_ar = true; cparams.fused_gdn_ch = true; cparams.auto_fgdn = false;` ([llama-context.cpp](https://github.com/ggml-org/llama.cpp/blob/b12110/src/llama-context.cpp)). `llama.h` nie ma przełącznika.
- Kernel CPU `ggml_compute_forward_gated_delta_net_one_chunk` dla każdej głowy przechodzi tokeny po kolei: skalowanie S, iloczyny skalarne dla `δ`, `ggml_vec_mad_f32` dla aktualizacji i iloczyny dla wyjścia ([ops.cpp](https://github.com/ggml-org/llama.cpp/blob/b12110/ggml/src/ggml-cpu/ops.cpp)).

Wniosek: na iPhonie prefill 18 warstw Gated DeltaNet, czyli większość „state prefill” z modelu kosztu `item_ms`, idzie dziś ścieżką sekwencyjną. Forma blokowa może być szybsza na NEON i Accelerate, bo zamienia pracę na GEMM. Nic tego jednak nie potwierdza, stąd ocena częściowa.

Następny krok:
1. W buildzie llama.cpp dla `BasalRuntime` zmienić jedną linię: `cparams.fused_gdn_ch = false`. Prefill pójdzie wtedy przez `build_delta_net_chunking`; decode nie ma znaczenia.
2. Zmierzyć na iPhonie Air, w trzech świeżych procesach: ms na element, szczyt `phys_footprint` przy `n_ubatch` 64 i 128 oraz odczyty względem referencji w granicy 0,01. Przy `n_ubatch` 64 każda porcja to jeden blok.
3. Jeśli ścieżka blokowa wygra, sprawdzić też wariant ChatLLM: podstawienie w przód zamiast `ggml_solve_tri`.

### T3. Prefill w porcjach z rezerwacją bufora na najgorszy przypadek

![T3: Prefill w porcjach z rezerwacją bufora na najgorszy przypadek](foldl--chatllm.cpp/t3.svg)

| | |
| --- | --- |
| Kategoria | `batching-scheduling` |
| Commity | [`ed24cd5361c5`](https://github.com/foldl/chatllm.cpp/commit/ed24cd5361c5986c9654628a5b0a4d5853c58f88) opcja `--batch_size` (domyślnie 4096) i rezerwacja dla liczby tokenów porcji, [`262a08540222`](https://github.com/foldl/chatllm.cpp/commit/262a085402227c8c79505dfa30df955a5261ba9f) prefill po 1 tokenie dla modeli z SWA, [`5069c203347c`](https://github.com/foldl/chatllm.cpp/commit/5069c203347cef90207470b515cb7f15e7d3d4bd) próba batchowania poniżej okna, [`60b75a3b613d`](https://github.com/foldl/chatllm.cpp/commit/60b75a3b613d885ec5b732e6e188fd9e6c1f9116) wycofanie próby |
| PR | Brak (commity bezpośrednio na `master`) |
| unpolar | **brak**: llama.cpp ma `n_batch` i `n_ubatch` z rezerwacją bufora, a unpolar wybrał `n_ubatch` pomiarem |

**Problem.** Do 2025-03 `batch_input` był wartością logiczną: model liczył cały prompt jednym grafem albo token po tokenie. Długi prompt w jednym grafie wymaga bufora obliczeń proporcjonalnego do liczby tokenów.

**Mechanizm.**
- `generate_next_token` (`src/models.cpp`) dzieli wejście na porcje `batch = batch_input > 1 ? batch_input : 1` i woła `run_model` dla każdej.
- Przy pierwszym wywołaniu `before_initial_run(ids_count, ...)` buduje graf dla porcji pełnej długości przy `past = max_length − ids_count`, czyli najgorszego przypadku dla uwagi. Na tym grafie wywołuje `ggml_backend_sched_reserve`, więc kolejne porcje i decode mieszczą się w raz przydzielonym buforze.
- Modele mogą obniżyć porcję:
  - Mistral, Mixtral, Phi-3, Gemma-2/3, gpt-oss i inne modele z SWA ustawiają `batch_input = false` (1 token);
  - Gemma-4 i Flint ustawiają `sliding_window − 1` ([`80cdc6c7a6d4`](https://github.com/foldl/chatllm.cpp/commit/80cdc6c7a6d417d839a77a4fe97d4de55d2ba80e));
  - Qwen3.5 do 2026-10 ustawiał 5 lub 9 ([T2. Chunked prefill Gated DeltaNet w Qwen3.5](#t2-chunked-prefill-gated-deltanet-w-qwen35)).
- Pomoc programu: „--batch_size N batch size (default: 4096)” i „note: trade-off between prompt throughput and memory usage.”

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.**
- Modele z SWA mają prefill w tempie decode.
- Próba prefillu porcjami, gdy prompt mieści się w oknie ([`5069c203347c`](https://github.com/foldl/chatllm.cpp/commit/5069c203347cef90207470b515cb7f15e7d3d4bd)), została cofnięta z opisem „It is not easy to do batch processing. Revert it.”

**Jak przenieść do innych silników.**
- Rezerwacja na najgorszy przypadek (największa porcja przy największym `past`) przed pierwszym obliczeniem daje stały szczyt pamięci i brak realokacji w trakcie.
- Rozmiar porcji to parametr, nie stała modelu: kompromis między przepustowością prefillu a buforem obliczeń.

**Przydatność dla unpolar.** Brak.
- llama.cpp b12110 ma te same mechanizmy (`n_batch`, `n_ubatch`, rezerwacja grafu w kontekście).
- unpolar ma już pomiar kompromisu: `n_ubatch` 64 daje 118,93 MB, a 128 daje 127,68 MB i jest o 13% szybsze (M27i).

### T4. Sliding-window KV cache: od Ring i Full do Partial cache

![T4: Sliding-window KV cache: od Ring i Full do Partial cache](foldl--chatllm.cpp/t4.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`e332c395a755`](https://github.com/foldl/chatllm.cpp/commit/e332c395a75521e2d613ed7e08b9d7a7788e3226) długość cache niezależna od `max_length`, Ring cache, [`72de787e020e`](https://github.com/foldl/chatllm.cpp/commit/72de787e020e7fa9bad95c67bc03cc74e3ace6ac) Full cache domyślny, [`262a08540222`](https://github.com/foldl/chatllm.cpp/commit/262a085402227c8c79505dfa30df955a5261ba9f) poprawki offsetów, [`39ce91365578`](https://github.com/foldl/chatllm.cpp/commit/39ce91365578dfff6ee3e0f6da692ba3a5d53b6b) Partial cache (zapas 64), [`94959ec5ca74`](https://github.com/foldl/chatllm.cpp/commit/94959ec5ca74487b7c484d977723b1993a8236f0) Partial cache domyślny, zapas 512, kopia przez `dup`, [`17cbc2a124db`](https://github.com/foldl/chatllm.cpp/commit/17cbc2a124dbfebbf674c1faad35da595a9d9e09) Phi-3 na SWA i zerowanie `cache_offset`, [`5b797e5e3fd1`](https://github.com/foldl/chatllm.cpp/commit/5b797e5e3fd11c2e8c014a340c80f3cf50b1cd70) usunięcie Ring i Full, wyrównanie dla GPU, SWA bez flash attention, [`dc31313a446d`](https://github.com/foldl/chatllm.cpp/commit/dc31313a446d7ff4295fd284ab6335819d71d22e) docs: „Ring cache is removed.”, [`80cdc6c7a6d4`](https://github.com/foldl/chatllm.cpp/commit/80cdc6c7a6d417d839a77a4fe97d4de55d2ba80e) porcje krótsze od okna |
| PR | Brak (commity bezpośrednio na `master`) |
| unpolar | **brak**: `qwen35` nie ma sliding window |

**Problem.**
- Mistral ma uwagę ograniczoną do okna W = 4096. Przed [`e332c395a755`](https://github.com/foldl/chatllm.cpp/commit/e332c395a75521e2d613ed7e08b9d7a7788e3226) ChatLLM ustawiał po prostu `max_length = sliding_window`; README: „Sliding-window attention is *not implemented* yet, `max_context_length` is set to `sliding_window`.”
- Kontekst był więc ograniczony do 4096 tokenów.

**Mechanizm.**
- **Wspólny fundament.** [`e332c395a755`](https://github.com/foldl/chatllm.cpp/commit/e332c395a75521e2d613ed7e08b9d7a7788e3226) oddzielił długość cache (`cache_length`) od `max_length` i dodał wirtualne `get_k_from_cache`/`get_v_from_cache`. Model wybiera politykę w czasie kompilacji przez `SlidingWindowAttentionImpl<W>`.
- **Ring cache** ([`e332c395a755`](https://github.com/foldl/chatllm.cpp/commit/e332c395a75521e2d613ed7e08b9d7a7788e3226)):
  - W wierszy, zapis pod `(cache_offset + n_past) % cache_length`;
  - przy każdym odczycie `ggml_get_rows` zbiera okno w kolejności chronologicznej, plus `ggml_cont` dla V;
  - komentarz w kodzie: „TODO: Optimize this !!! (after ggml support matrix with ring buffer?) This is just a proof of concept.”
- **Full cache** ([`72de787e020e`](https://github.com/foldl/chatllm.cpp/commit/72de787e020e7fa9bad95c67bc03cc74e3ace6ac)): `cache_length = max_length`, odczyt to widok ostatnich W wierszy bez kopii. Mało pracy, ale pamięć jak bez SWA.
- **Partial cache** (od [`94959ec5ca74`](https://github.com/foldl/chatllm.cpp/commit/94959ec5ca74487b7c484d977723b1993a8236f0) domyślny, w HEAD jedyny):
  - liniowy bufor `W + extra_len` wierszy (domyślnie 512) z przesuwaną bazą `cache_offset`;
  - odczyt to widok;
  - gdy następny zapis się nie mieści, ostatnie `W − qlen` wierszy K i V jest kopiowanych na początek przez `ggml::dup` i `cpy`. Źródło i cel się nakładają, dlatego [`94959ec5ca74`](https://github.com/foldl/chatllm.cpp/commit/94959ec5ca74487b7c484d977723b1993a8236f0) zamienił `ggml_cpy_inplace` na `dup` + `cpy`.
- [`5b797e5e3fd1`](https://github.com/foldl/chatllm.cpp/commit/5b797e5e3fd11c2e8c014a340c80f3cf50b1cd70) (2026-04):
  - usunął Ring i Full z kodu;
  - dodał `cont` dla źle wyrównanego widoku V na GPU („TODO: optimization: re-org the shape of v_cache? or waiting for ggml to support misaligned mul_mat.”);
  - wyłączył flash attention dla warstw SWA.

**Efekt.** Commity i PR nie podają pomiarów. Jedyne porównanie jest jakościowe, z docs/models.md: „Partial cache: less RAM is needed, and faster than ring cache (**default**).” oraz „Ring cache (i.e. rolling cache): least RAM, but current implementation is *naive* (slow).”

Interpretacja (arytmetyka z kodu, Mistral-7B, 32 warstwy, K i V po 1024 wartości na token w F16):
- Partial cache to 4608 × 1024 × 2 B × 2 × 32 = 576 MiB;
- Full cache przy `max_length` 32 768 to 4 GiB.

**Koszty i ograniczenia.**
- Przesunięcie kosztuje kopię `W − qlen` wierszy co `extra_len + qlen` tokenów. `extra_len` wymienia pamięć na częstotliwość kopiowania.
- Ring i Full działały poprawnie tylko dla `qlen == 1`, stąd prefill po tokenie ([T3. Prefill w porcjach z rezerwacją bufora na najgorszy przypadek](#t3-prefill-w-porcjach-z-rezerwacją-bufora-na-najgorszy-przypadek)).
- Docs: „Note: precision of these implementations differs, which causes different results.”
- Interpretacja z kodu (niesprawdzona): przy porcjach `qlen > 1` maska przyczynowa liczona od bezwzględnego `n_past` może nie pasować do obciętego widoku K. Sesja nie zapisuje `cache_offset`.

**Jak przenieść do innych silników.**
- Gdy backend nie ma uwagi czytającej ring buffer, liniowy bufor z zapasem i rzadkim przesunięciem daje odczyt bez kopii przy pamięci bliskiej W.
- Kopię nakładających się zakresów trzeba robić przez bufor pośredni.
- Dotyczy silników lokalnych dla modeli z SWA (Mistral, Gemma, Phi-3).

**Przydatność dla unpolar.** Brak. Warstwy uwagi `qwen35` mają pełny kontekst, a 18 warstw Gated DeltaNet ma stały stan.

### T5. Wybór typu KV cache i kwantyzacja samego K

![T5: Wybór typu KV cache i kwantyzacja samego K](foldl--chatllm.cpp/t5.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`44e85e384d63`](https://github.com/foldl/chatllm.cpp/commit/44e85e384d6386b3b8bc85950b7d97fd8b694c25) typ cache jako parametr (`--cache_type f32 / f16`), [`884921b39aba`](https://github.com/foldl/chatllm.cpp/commit/884921b39aba82c13d5ebd24a29e830f1677729c) kwantyzacja samego K, przesunięcia przez `row_size`, [`d399b08e794b`](https://github.com/foldl/chatllm.cpp/commit/d399b08e794b63c138270959e05628dd9bee2eea) poprawka dla Vulkana, [`cb9b44499fad`](https://github.com/foldl/chatllm.cpp/commit/cb9b44499fadf65ac8b491052e2eeb8fe867e673) V w typie cache w układzie flash attention, `type_fallback` na rozmiar głowy |
| PR | Brak (commity bezpośrednio na `master`) |
| unpolar | **częściowa**: KV cache to 12,6 MB w 6 warstwach uwagi; K w Q8_0 daje ok. 3 MB marginesu, K i V ok. 6 MB, jeśli dryf odczytów zmieści się w 0,01 |

**Problem.** KV cache był zawsze w F16, a nie wszędzie jest na to pamięć.

**Mechanizm.**
- **Wybór typu.** [`44e85e384d63`](https://github.com/foldl/chatllm.cpp/commit/44e85e384d6386b3b8bc85950b7d97fd8b694c25) dodał `InitContext::cache_dtype` i opcję, która w HEAD nazywa się `--cache_dtype T` (domyślnie `f16`; dowolna nazwa typu ggml, nieznana daje F16).
- **Kwantyzacja K.** [`884921b39aba`](https://github.com/foldl/chatllm.cpp/commit/884921b39aba82c13d5ebd24a29e830f1677729c):
  - przeniósł cache do `KVCacheAttention`;
  - zmienił wszystkie przesunięcia z `element_size × n` na `row_size × n`, co jest konieczne dla bloków;
  - ustawia typ K na `type_fallback(cache_dtype, …)`: typ zostaje, jeśli rozmiar bloku dzieli wymiar, inaczej Q8_0, a potem F16.
  - Zapis to `ggml::cpy`, które kwantyzuje F32 do typu cache.
- **Dlaczego V zostaje w F16.** V jest w trybie eager przechowywane transponowane (`[len, head_size]`) i zapisywane po jednym elemencie na kanał, więc bloki kwantyzacji by się rozpadły.
- **Kwantyzowane V.** Dopiero układ V z flash attention ([T6. Flash attention z drugim układem V w cache](#t6-flash-attention-z-drugim-układem-v-w-cache)) pozwala je kwantyzować.
- **Poprawka dla Vulkana.** [`d399b08e794b`](https://github.com/foldl/chatllm.cpp/commit/d399b08e794b63c138270959e05628dd9bee2eea) dodaje `cont` po permutacji skwantyzowanego K. Opis commita: „fix k_cache quantization for Vulkan.” i „Performance is bad. this is still a WIP.”

**Efekt.** Commity i PR nie podają pomiarów. Rozmiary z bloków ggml (Q8_0 to 34 B na 32 wartości): K w Q8_0 z V w F16 daje ok. 77% rozmiaru F16, K i V w Q8_0 ok. 53%.

**Koszty i ograniczenia.**
- Interpretacja z kodu vendorowanego Vulkana: `mul_mat` Vulkana wymaga ciągłego skwantyzowanego `src0`, a kopia skwantyzowany→skwantyzowany z niespójnego widoku nie jest wspierana. `cont` wraca więc na CPU w każdym kroku dla każdej warstwy, i tak jest w HEAD.
- `cont` jest bezwarunkowy, także na CPU, gdzie `mul_mat` mógłby czytać wiersze z krokiem.
- Interpretacja: kwantyzowany cache razem z `-Os` w modelach MLA wygląda na niebezpieczny, bo przesunięcia V nie są tam liczone blokami.

**Jak przenieść do innych silników.**
- Kwantyzować najpierw ten tensor, który jest zapisywany całymi wierszami (zwykle K).
- Przed włączeniem sprawdzić, czy każdy backend wspiera operacje na permutowanych, skwantyzowanych widokach. Inaczej scheduler cicho przeniesie je na CPU.

**Przydatność dla unpolar.** Częściowa.
- llama.cpp b12110 ma typy `type_k` i `type_v`, więc nie ma czego portować.
- Wartość to dźwignia pamięci: 12,6 MB KV na iOS (D29).
- K w Q8_0 zdjęłoby ok. 3 MB, K i V ok. 6 MB (interpretacja z rozmiarów bloków). To przydatne głównie przy dłuższym kontekście (`n_ctx` 2 048 na iPadzie).
- Różnica między platformami zużywa już 9,675e-03 z budżetu 0,01. Każdy dryf z kwantyzacji cache trzeba więc zmierzyć: trzy świeże procesy, szczyt footprint, odczyty względem referencji.

### T6. Flash attention z drugim układem V w cache

![T6: Flash attention z drugim układem V w cache](foldl--chatllm.cpp/t6.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`cb9b44499fad`](https://github.com/foldl/chatllm.cpp/commit/cb9b44499fadf65ac8b491052e2eeb8fe867e673) wprowadzenie (`-fa on`, drugi układ V, maska jako wejście), [`13ac5f6f9d8a`](https://github.com/foldl/chatllm.cpp/commit/13ac5f6f9d8af5bbc70a561e5526aa59aa1c3f74) brakujące wywołania `before_eval`, [`5b797e5e3fd1`](https://github.com/foldl/chatllm.cpp/commit/5b797e5e3fd11c2e8c014a340c80f3cf50b1cd70) flash attention wyłączone dla warstw SWA |
| PR | Brak (commity bezpośrednio na `master`) |
| unpolar | **brak**: ten sam operator `ggml_flash_attn_ext` jest w llama.cpp, które samo rozstrzyga flash attention |

**Problem.** Uwaga eager materializuje macierz wyników `[heads, qlen, n_kv]` w F32 (`mul_mat_set_prec(..., GGML_PREC_F32)`). Do tego wymaga V transponowanego, którego nie da się kwantyzować ([T5. Wybór typu KV cache i kwantyzacja samego K](#t5-wybór-typu-kv-cache-i-kwantyzacja-samego-k)).

**Mechanizm.**
- Opcja `-fa MODE` / `--flash_attn MODE` (`0 | off | 1 | on`, domyślnie wyłączona).
- `CoreAttention::cross_attention_after_pe` woła `ggml::flash_attention`, czyli `ggml_flash_attn_ext`. Komentarz w nagłówku opisuje układy: V „!! not transposed !!”, wynik „!! permuted !!”.
- Maska przyczynowa F16 jest wejściem `rt_mask`, które `before_eval` wypełnia na hoście przed każdym `compute`. [`13ac5f6f9d8a`](https://github.com/foldl/chatllm.cpp/commit/13ac5f6f9d8af5bbc70a561e5526aa59aa1c3f74) dodał brakujące wywołania w modelach z własną pętlą.
- Układ V wybierany przy konstrukcji warstwy:
  - `Len_HeadSize_Heads_Batch` dla eager: F16, transponowane;
  - `HeadSize_Len_Heads_Batch` dla FA: typ z `--cache_dtype`, zapis `set_rows`.
- Układ FA jest wybierany także przy `-Os` ([T8. Tryb pamięci MLA: w cache tylko latent](#t8-tryb-pamięci-mla-w-cache-tylko-latent)). Wtedy uwaga eager co krok robi `transpose` + `cont` całego V.
- Bez FA zostają warstwy SWA ([`5b797e5e3fd1`](https://github.com/foldl/chatllm.cpp/commit/5b797e5e3fd11c2e8c014a340c80f3cf50b1cd70)), tryb pamięci MLA i AlphaGeo.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.**
- Interpretacja z kodu: gałąź FA woła operator z `max_bias = 0` i `logit_softcap = 0` i pomija `soft_max_attach_sinks`. Modele z softcap lub sinks dałyby więc inny wynik.
- Warstwy bez cache ([T9. Modele bez KV cache: embedding, reranker i współdzielone KV](#t9-modele-bez-kv-cache-embedding-reranker-i-współdzielone-kv)) wyglądają na niezgodne z `-fa on`.
- Maska jest budowana na hoście i wysyłana przy każdym obliczeniu.

**Jak przenieść do innych silników.**
- Układ cache zależy od ścieżki uwagi, więc trzeba go wybierać w jednym miejscu (tu `VShapeFromCache`) razem z typem cache.
- Przy włączaniu FA trzeba sprawdzić, czy wszystkie modyfikacje wyników (softcap, sinks, ALiBi) przechodzą przez parametry operatora.

**Przydatność dla unpolar.** Brak.
- unpolar używa llama.cpp, które wywołuje ten sam `ggml_flash_attn_ext`.
- b12110 rozstrzyga flash attention sondą (`auto_fa`).
- ChatLLM nie wnosi tu mechanizmu, którego llama.cpp nie ma.

### T7. Stan rekurencyjny Gated DeltaNet w F16

![T7: Stan rekurencyjny Gated DeltaNet w F16](foldl--chatllm.cpp/t7.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`4eeb4560a3fc`](https://github.com/foldl/chatllm.cpp/commit/4eeb4560a3fc3836645859aadb1eb0f8f8e73b99) stan `QwenGatedDeltaNet::state` w F16 zamiast F32, zerowanie przez `tensor_memset` |
| PR | Brak (commity bezpośrednio na `master`) |
| unpolar | **częściowa**: stan rekurencyjny to 40,4 MB z 130 MB na iOS, F16 zdjęłoby ok. 18,9 MB; w llama.cpp typ jest na sztywno F32, a budżet dokładności 0,01 jest prawie zużyty |

**Problem.** W modelu hybrydowym każda warstwa Gated DeltaNet trzyma stan S o rozmiarze `head_v_dim × head_k_dim × num_v_heads`. Ten stan nie rośnie z kontekstem, ale przy małym modelu i krótkim kontekście to on, a nie KV cache, dominuje w pamięci stanu.

**Mechanizm.**
- [`4eeb4560a3fc`](https://github.com/foldl/chatllm.cpp/commit/4eeb4560a3fc3836645859aadb1eb0f8f8e73b99) („save ram: qwen3.5 & mla support f16 cache and new `-Os` option”, 2026-03-10) zmienił typ `state` z `GGML_TYPE_F32` na `GGML_TYPE_F16`. Usunięto komentarz „PERFORMANCE: F32 to make scale/out_proj happy”.
- Zerowanie przy `n_past < 1` to teraz `Backend::tensor_memset(state, 0)` zamiast operacji w grafie.
- Odczyt i zapis:
  - ścieżka rekurencyjna rzutuje stan do F32, jeśli jest skwantyzowany;
  - ścieżka blokowa ([T2. Chunked prefill Gated DeltaNet w Qwen3.5](#t2-chunked-prefill-gated-deltanet-w-qwen35)) czyta go przez `cont(transpose(...))`, czyli do F32;
  - nowy stan wraca przez `ggml::cpy(last_state, state)`: F32 do F16, raz na uruchomienie grafu.
- Stan konwolucji (`CausalConv1D`) zostaje w F32. Zmiana nie zależy od `-Os` ani `--cache_dtype`.
- Komentarz w HEAD: „OPT: `state` is relatively small. ggml::type_fallback(ctx->cache_dtype, head_v_dim)”, czyli pomysł na kwantyzację stanu, niezrealizowany.

**Efekt.** Commit nie podaje pomiarów ani sprawdzenia dokładności. Pamięć stanu S spada o połowę: `head_v_dim × head_k_dim × num_v_heads × 2 B` zamiast `× 4 B`.

**Koszty i ograniczenia.**
- Stan sumuje informację z całej sekwencji, więc każde zaokrąglenie do F16 przenosi się dalej.
- Interpretacja: w ChatLLM zaokrąglenie następuje raz na porcję, nie na token, co ogranicza dryf. Brak jednak zapisanego testu.

**Jak przenieść do innych silników.** Dla modeli hybrydowych (Qwen3.5, Qwen3-Next, Mamba) na urządzeniach z małą pamięcią:
1. Stan przechowywać w F16.
2. Na czas obliczeń rzutować go do F32.
3. Zapisywać z powrotem raz na porcję.
4. Dokładność sprawdzić na długich promptach, bo błąd rośnie z liczbą porcji.

**Przydatność dla unpolar.** Częściowa, z największym potencjałem pamięciowym w tej analizie.
- Interpretacja: przy wymiarach Qwen3.5-0.8B (16 głów 128 × 128, `conv_kernel` 4, `key_dim` i `value_dim` 2 048) 18 warstw × 2 sekwencje × (1 048 576 B stanu S + 73 728 B stanu konwolucji) daje 40 402 944 B. To dokładnie 40,4 MB „recurrent state” z budżetu iOS (D29).
- Sam stan S to 37,7 MB. F16 zdjęłoby 18 874 368 B, czyli ok. 18,9 MB: margines przy `n_ubatch` 64 wzrósłby z 11,1 MB do ok. 30 MB, a przy 128 z 2,32 MB do ok. 21 MB.
- Przeszkody w llama.cpp b12110:
  - `llama-model.cpp` wpisuje `recurrent_type_r` i `recurrent_type_s` jako `GGML_TYPE_F32` ([llama-model.cpp](https://github.com/ggml-org/llama.cpp/blob/b12110/src/llama-model.cpp));
  - kernel CPU `ggml_compute_forward_gated_delta_net` dla typu innego niż F32 kończy się `GGML_ABORT`.
- Port wymaga trzech zmian: typ stanu F16, `ggml_cast` do F32 przed operatorem i kopia F32→F16 po nim.
- Rozstrzyga dokładność: różnica między platformami zużywa już 9,675e-03 z 0,01. Pomiar na iPhonie (trzy świeże procesy, szczyt footprint, ms na element, odczyty) musi pokazać dodatkowy dryf poniżej ok. 3e-4.

### T8. Tryb pamięci MLA: w cache tylko latent

![T8: Tryb pamięci MLA: w cache tylko latent](foldl--chatllm.cpp/t8.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`aa19f6d51e1d`](https://github.com/foldl/chatllm.cpp/commit/aa19f6d51e1dc92c16abc077cce292eb5e05ad43) tryb pamięci MLA dla DeepSeek V2 (wtedy nieosiągalny), [`44e85e384d63`](https://github.com/foldl/chatllm.cpp/commit/44e85e384d6386b3b8bc85950b7d97fd8b694c25) cache MLA wymuszony na F32 przez `CacheTypeChanger`, [`4eeb4560a3fc`](https://github.com/foldl/chatllm.cpp/commit/4eeb4560a3fc3836645859aadb1eb0f8f8e73b99) opcja `-Os` włącza tryb pamięci, cache w typie z `--cache_dtype` |
| PR | Brak (commity bezpośrednio na `master`) |
| unpolar | **brak**: `qwen35` nie ma MLA |

**Problem.** Multi-head latent attention (MLA, DeepSeek V2 i pochodne) kompresuje K i V do wspólnego latentu `kv_lora`. Domyślny „tryb szybkości” ChatLLM i tak rozpakowuje go i trzyma w cache pełne K i V wszystkich głów.

**Mechanizm.** `BaseMLAttention` (`models/deepseek.h`) ma dwa tryby:
- **Tryb szybkości:** cache K o szerokości `(qk_nope_head_dim + rope_dim) × num_kv_heads` i V o szerokości `v_head_dim × num_kv_heads`.
- **Tryb pamięci:** komentarz w kodzie „for opt_speed == false: k_pe -> K cache; kv_lora -> V cache.”
  - K cache trzyma tylko klucz pozycyjny `k_pe` (`rope_dim`, jedna głowa);
  - V cache trzyma `kv_lora` (`kv_lora_rank`);
  - w każdym kroku `u_k_nope_proj` i `u_v_proj` rozpakowują latent całego kontekstu, potem `concat` z powtórzonym `k_pe` i uwaga eager.

Kod istniał od 2024-05 ([`aa19f6d51e1d`](https://github.com/foldl/chatllm.cpp/commit/aa19f6d51e1dc92c16abc077cce292eb5e05ad43)), ale był martwy: model tworzył tylko wariant szybkości. Dopiero [`4eeb4560a3fc`](https://github.com/foldl/chatllm.cpp/commit/4eeb4560a3fc3836645859aadb1eb0f8f8e73b99) dodał `-Os` („optimize for size (default: optimize for speed). Use by MLA.”). Opcja przez `BlockParams::Optimization::speed` przełącza tryb i zdejmuje wymuszenie F32.

**Efekt.** Commity i PR nie podają pomiarów. Docs: „Two optimization modes are defined: speed (default) and memory.”

Interpretacja z opublikowanej konfiguracji DeepSeek-V2-Lite (16 głów, `qk_nope` 128, `rope` 64, `v_head` 128, `kv_lora_rank` 512): 5 120 wobec 576 elementów na token i warstwę, ok. 8,9 razy mniej.

**Koszty i ograniczenia.**
- Brak absorpcji wag w Q. Każdy krok projektuje latent wszystkich `n_past + qlen` tokenów do K i V, więc koszt decode rośnie liniowo z kontekstem.
- Tryb pamięci omija flash attention.
- Interpretacja z kodu: kwantyzowany `--cache_dtype` z `-Os` jest niebezpieczny ([T5. Wybór typu KV cache i kwantyzacja samego K](#t5-wybór-typu-kv-cache-i-kwantyzacja-samego-k)).

**Jak przenieść do innych silników.**
- Dla MLA lepiej trzymać w cache latent i absorbować `u_k_nope_proj` w Q oraz `u_v_proj` w projekcję wyjścia (jak w vLLM i llama.cpp). Wtedy oszczędność pamięci nie kosztuje rozpakowywania kontekstu w każdym kroku.
- Wersja ChatLLM bez absorpcji ma sens tylko przy krótkich kontekstach.

**Przydatność dla unpolar.** Brak. Uwaga w `qwen35` to zwykłe GQA w 6 warstwach.

### T9. Modele bez KV cache: embedding, reranker i współdzielone KV

![T9: Modele bez KV cache: embedding, reranker i współdzielone KV](foldl--chatllm.cpp/t9.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`64cf82e3ce8c`](https://github.com/foldl/chatllm.cpp/commit/64cf82e3ce8ceb3d4c9f0eff70f4c58574d668e2) `DisableCache` dla modeli embedding i reranker, [`b58627a6cf63`](https://github.com/foldl/chatllm.cpp/commit/b58627a6cf6380a868a714831bdcb425d491e562) poprawka wartości domyślnej („cache, cache.”) |
| PR | Brak (commity bezpośrednio na `master`) |
| unpolar | **brak**: pytanie unpolar startuje z kopii stanu elementu (`llama_memory_seq_cp`), więc cache jest potrzebny |

**Problem.** Modele embedding i reranker (Qwen3-Embedding, Qwen3-Reranker, Qwen3-VL-Embedding i Reranker) liczą jedno przejście po całym wejściu. Mimo to dostawały pełny KV cache na `max_length`.

**Mechanizm.**
- `BlockParams::DisableCache` to statyczna flaga ustawiana na czas konstrukcji modelu przez `PreludeCacheDisable`.
- Konstruktor `KVCacheAttention` ustawia `cache_length = 0` i alokuje tylko zastępcze tensory 1×1.
- `save_to_cache` zapamiętuje bieżące K i V, a uwaga liczy się tylko na bieżącej porcji.
- Ten sam mechanizm w HEAD wykorzystuje Gemma 4: warstwy ze współdzielonym KV czytają cache ostatniej warstwy bez współdzielenia i nie mają własnego.
- Pierwsza wersja ([`64cf82e3ce8c`](https://github.com/foldl/chatllm.cpp/commit/64cf82e3ce8ceb3d4c9f0eff70f4c58574d668e2)) inicjowała flagę na `true` i wyłączała cache we wszystkich modelach. Poprawka przyszła tego samego dnia ([`b58627a6cf63`](https://github.com/foldl/chatllm.cpp/commit/b58627a6cf6380a868a714831bdcb425d491e562)).

**Efekt.** Commity i PR nie podają pomiarów. Oszczędność to cały KV cache modelu: `num_layers × max_length × (K + V) × 2 B` w F16.

**Koszty i ograniczenia.**
- Działa tylko, gdy całe wejście mieści się w jednej porcji.
- Interpretacja z kodu: warstwy bez cache wyglądają na niezgodne z `-fa on`.

**Jak przenieść do innych silników.** Modele jednoprzebiegowe (embedding, reranking, klasyfikacja) powinny tworzyć się bez KV cache. Dotyczy zwłaszcza silników z RAG, które trzymają taki model obok LLM.

**Przydatność dla unpolar.** Brak. Odczyt unpolar to jedno przejście, ale z dwiema sekwencjami: stan elementu jest dekodowany raz i kopiowany dla pytania. Cache uwagi (12,6 MB) jest więc częścią mechanizmu.

### T10. MoE na złożonych wagach ekspertów jednym mul_mat_id

![T10: MoE na złożonych wagach ekspertów jednym mul_mat_id](foldl--chatllm.cpp/t10.svg)

| | |
| --- | --- |
| Kategoria | `model-architecture` |
| Commity | [`3abf7d2c2447`](https://github.com/foldl/chatllm.cpp/commit/3abf7d2c2447f2e9e7bf696c652abb907a398461) złożone wagi ekspertów i `ggml_mul_mat_id`, [`912bacc9e474`](https://github.com/foldl/chatllm.cpp/commit/912bacc9e474eb4c175ca034cfe72c28a8ac48a1) `EFFECTIVE_EXPERTS_PER_TOK` dla Grok-1, [`a2c04fd415ab`](https://github.com/foldl/chatllm.cpp/commit/a2c04fd415ab34603f83caefee3258e672e1654e) ten sam parametr dla DeepSeek V2 |
| PR | Brak (commity bezpośrednio na `master`) |
| unpolar | **brak**: model gęsty |

**Problem.** Do 2024-07 każdy ekspert był osobnym `SiLUMLP`, a warstwa MoE wołała stare `ggml_mul_mat_id(ctx, as[], n_as, ids, id, b)` osobno dla każdego z `k` wybranych slotów i każdej z trzech projekcji.

**Mechanizm.**
- [`3abf7d2c2447`](https://github.com/foldl/chatllm.cpp/commit/3abf7d2c2447f2e9e7bf696c652abb907a398461) („update ggml; update MoE.”) przyszedł razem z nowym API ggml. `MultiLinear` trzyma jeden tensor 3-D `[in_features, out_features, num_experts]`.
- `BaseSparseMLP` robi kolejno: softmax, `ggml_top_k`, wagi przez `get_rows`, opcjonalną renormalizację. Potem trzy wywołania `ggml_mul_mat_id(W, x, selected)` (gate, up, down) i suma po slotach.
- Loader czyta tensory pojedynczych ekspertów z pliku (`experts.N.w1.weight`) wprost do wycinków złożonego tensora, więc stare pliki modeli działają.
- Liczba tensorów na warstwę spadła z `11 + NUM_EXPERTS × 3` do `11 + 3`.
- `EFFECTIVE_EXPERTS_PER_TOK` („make it easy to test with different number of experts.”) to parametr szablonu dla top-k routera. W HEAD każdy model ustawia go na wytrenowane top-k.

**Efekt.** Commity i PR nie podają pomiarów. Interpretacja: jedno mnożenie na projekcję pozwala backendowi grupować tokeny po ekspertach w prefillu.

**Koszty i ograniczenia.**
- Składanie ekspertów przy ładowaniu to jedno przejście po ich wagach.
- Mniej ekspertów niż w treningu wymaga przebudowy i nie ma testu jakości.

**Jak przenieść do innych silników.** Dotyczy silników MoE na ggml. Wagi ekspertów trzymać jako jeden tensor na projekcję i używać `mul_mat_id`. Format plików może zostać po staremu, jeśli loader składa wycinki.

**Przydatność dla unpolar.** Brak. `qwen35` 0,8B jest gęsty.

### T11. Eksperci MoE na CPU

![T11: Eksperci MoE na CPU](foldl--chatllm.cpp/t11.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`7fd47f10aa46`](https://github.com/foldl/chatllm.cpp/commit/7fd47f10aa46a8943ec107f125c18ea5f97000ae) opcja `+moe_on_cpu` i `CPUMover`, [`2dee2b57186b`](https://github.com/foldl/chatllm.cpp/commit/2dee2b57186b8cac3bfc1e3d21b448868c511269) eksperci przeniesieni do klasy pochodnej (od tego momentu ich wagi nie trafiają na CPU, interpretacja z kodu) |
| PR | Brak (commity bezpośrednio na `master`) |
| unpolar | **brak**: model gęsty, bez GPU na iOS |

**Problem.** Wagi ekspertów to większość dużego modelu MoE i nie mieszczą się w VRAM.

**Mechanizm.**
- `+moe_on_cpu` („alway use CPU for sparse operations (MoE)”) ustawia `LayerAllocatorManager::cpu_override` przez RAII `CPUMover`.
- Wszystko, co powstaje w zasięgu przełącznika, trafia do „faked” warstwy CPU ([T1. Rozmieszczanie warstw na urządzeniach: scheduler ggml i alokator na warstwę](#t1-rozmieszczanie-warstw-na-urządzeniach-scheduler-ggml-i-alokator-na-warstwę)).
- W [`7fd47f10aa46`](https://github.com/foldl/chatllm.cpp/commit/7fd47f10aa46a8943ec107f125c18ea5f97000ae) konstruktor `BaseSparseMLP` tworzył `CPUMover` po `gate`, więc wagi `experts_gate`, `experts_up`, `experts_down` lądowały w RAM hosta.
- W `forward` drugi `CPUMover` po `gate.forward` przypina do CPU wybór ekspertów, `mul_mat_id` i sumę.
- Komentarz w kodzie: „when `+moe_on_cpu` is set, all things are done on CPU except for `gate`”.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.**
- Przełącznik działa wszystko albo nic na model.
- Aktywacje przechodzą dwa razy na warstwę MoE.
- W HEAD konstruktor `GenericSparseMLP` tworzy `CPUMover` i usuwa go jeszcze w swoim ciele, a `MultiMLP experts` z `BaseSparseMLP` powstaje później. Stan taki trwa od [`2dee2b57186b`](https://github.com/foldl/chatllm.cpp/commit/2dee2b57186b8cac3bfc1e3d21b448868c511269).
- Interpretacja (niesprawdzona uruchomieniem): wagi ekspertów trafiają do bufora warstwy na GPU, a operacje nadal są przypięte do CPU. Opcja nie oszczędza wtedy VRAM i wymusza kopie wag.

**Jak przenieść do innych silników.** Placement przez RAII przy konstrukcji jest wygodny, ale kruchy wobec refaktorów: kolejność konstrukcji członków decyduje o urządzeniu. Lepiej przypisywać urządzenie po nazwie tensora (jak `--override-tensor` w llama.cpp) i testować, gdzie wagi faktycznie leżą.

**Przydatność dla unpolar.** Brak.

### T12. Ładowanie wag przez fread do buforów backendu zamiast mmap

![T12: Ładowanie wag przez fread do buforów backendu zamiast mmap](foldl--chatllm.cpp/t12.svg)

| | |
| --- | --- |
| Kategoria | `loading-startup` |
| Commity | [`f155e6cba2da`](https://github.com/foldl/chatllm.cpp/commit/f155e6cba2dac3d5d8f6f9008b7af3df2d58c565) loader bez `mmap` („mapped file is not used anymore.”), [`9a167e8819b5`](https://github.com/foldl/chatllm.cpp/commit/9a167e8819b55b481bf4ec73ad9014e04044fe1b) na gałęzi `gpu`, scalonej w [`c45c7e13895a`](https://github.com/foldl/chatllm.cpp/commit/c45c7e13895a0f3768f3815476651cc46120599c): bufor backendu na tensor i wysyłanie porcjami, [`9f9a4b0d3747`](https://github.com/foldl/chatllm.cpp/commit/9f9a4b0d374736fa7b47c0908ef627b6cefeb863) wirtualny destruktor `DataReader` (zamyka plik) |
| PR | [#115](https://github.com/foldl/chatllm.cpp/pull/115) dla [`9f9a4b0d3747`](https://github.com/foldl/chatllm.cpp/commit/9f9a4b0d374736fa7b47c0908ef627b6cefeb863); poza tym brak |
| unpolar | **brak**: unpolar wymaga zmapowanych wag; to odwrotny kierunek |

**Problem.** Do 2024-07 `ModelLoader` opakowywał `MappedFile` (`mmap` lub `MapViewOfFile`), a `tensor->data` wskazywało wprost do mapowania. Commit nie podaje powodu zmiany. Interpretacja: wagi w pamięci GPU nie mogą wskazywać na mapowanie pliku, a backend scheduler z gałęzi `gpu` wymagał buforów backendu.

**Mechanizm.**
- `ModelLoader(path)` tworzy `SimpleFile` (`fopen`, `fseeko64`, `fread`).
- `load_all_tensors` czyta tylko nagłówki do `tensor_dict` i przeskakuje dane.
- `TensorInfo::load` alokuje bufor backendu na tensor i czyta dane:
  - dla hosta wprost przez `fread`;
  - dla GPU porcjami `BUF_SIZE = 1024 * 1000` B przez `ggml_backend_tensor_set`.
- W HEAD klasa `MappedFile` istnieje, ale nikt jej nie tworzy.

**Efekt.** Commity i PR nie podają pomiarów. PR #115 o wycieku: „Memory leak significantly reduced after calling `destroy()`”. Liczb nie podaje.

**Koszty i ograniczenia.**
- Wagi stają się pamięcią anonimową procesu: czytane w całości przy starcie, bez współdzielenia stron między procesami.
- Wysyłanie do GPU jest synchroniczne, bez nakładania odczytu z dysku i kopii.
- Zysk: dowolne miejsce docelowe i konwersja typu przy ładowaniu ([T13. Re-kwantyzacja wag przy ładowaniu](#t13-re-kwantyzacja-wag-przy-ładowaniu)).

**Jak przenieść do innych silników.**
- Wybór `mmap` czy `fread` zależy od tego, jak system liczy pamięć procesu.
- Na serwerze z GPU `fread` do buforów urządzenia jest naturalny.
- Na urządzeniach z limitem pamięci liczonym od stron brudnych (iOS) `mmap` jest konieczny.

**Przydatność dla unpolar.** Brak, a lekcja jest odwrotna.
- W budżecie iOS zmapowane wagi to 1,0 MB, bo czyste strony pliku nie wchodzą do `phys_footprint`.
- Interpretacja: `pico-t` (575 619 136 B) wczytany przez `fread` byłby pamięcią anonimową i sam przekroczyłby limit 180 MiB.
- unpolar ma to już zapisane jako regułę (`load_mode = MMAP`, PERF-08).

### T13. Re-kwantyzacja wag przy ładowaniu

![T13: Re-kwantyzacja wag przy ładowaniu](foldl--chatllm.cpp/t13.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`537b4159f7a8`](https://github.com/foldl/chatllm.cpp/commit/537b4159f7a88ab516fd575270d96996125d4c6c) opcja `--re_quantize`, [`e16d9150caf4`](https://github.com/foldl/chatllm.cpp/commit/e16d9150caf4f099e2adac0996b7498243da0dca) poprawka dla ekspertów MoE, [`60fad005f438`](https://github.com/foldl/chatllm.cpp/commit/60fad005f438cb5c66f168cafb24f064bd1c0e3b) `type_fallback` przez Q8_0 |
| PR | Brak (commity bezpośrednio na `master`) |
| unpolar | **brak**: tylko Q8_0, bez konwersji wag w pamięci |

**Problem.** Użytkownik ma plik w jednym typie (np. Q8_0), a chce mniejszy model bez ponownej konwersji z oryginału.

**Mechanizm.**
- `--re_quantize Q` nadpisuje `config.dtype` przed budową modelu, więc wagi tworzone z `ctx->dtype` dostają nowy typ (przez `type_fallback`).
- `TensorInfo::read_tensor_data` dla każdego tensora:
  1. czyta źródło do `buf_q`;
  2. dekwantyzuje `ggml::to_float` do F32;
  3. kwantyzuje referencyjnym `ggml::from_float`;
  4. wysyła do bufora backendu.
- `to_float` i `from_float` dzielą wiersze na `hardware_concurrency()` wątków.
- [`e16d9150caf4`](https://github.com/foldl/chatllm.cpp/commit/e16d9150caf4f099e2adac0996b7498243da0dca) konwertuje każdego eksperta osobno, z jego kształtem i typem z pliku.
- Pomoc: „re-quantize model weights during loading (Q ::= q8_0 | q4_0 | q4_1 | q4_k | ...)” i „note: it does not make sense to re-quantize to a larger size.”

**Efekt.** Commity i PR nie podają pomiarów. Szczyt pamięci rośnie o `4·n + max(źródło, cel)` bajtów dla największego tensora (n jego elementów); docelowe wagi zajmują mniej.

**Koszty i ograniczenia.**
- Konwersja przy każdym ładowaniu, wynik nie jest zapisywany.
- Jakość ograniczona jakością źródła.
- Interpretacja: typy bez `from_float_ref` (np. `iq2_xxs`) są przyjmowane przez parser, ale nie mają funkcji kwantyzacji.

**Jak przenieść do innych silników.** Konwersja przy ładowaniu tensor po tensorze, z buforem F32 tylko dla bieżącego tensora, pozwala rozdawać jeden plik i dobierać typ do sprzętu. Wynik warto zapisywać do cache na dysku, żeby nie płacić za nią przy każdym starcie.

**Przydatność dla unpolar.** Brak.
- unpolar dopuszcza tylko Q8_0 (MODEL-04).
- Konwersja wag w pamięci to rodzaj repackingu, wykluczony przez PERF-08.
- Bufor F32 największego tensora (embedding) nie zmieściłby się w budżecie iOS.

### T14. Kwantyzacja Q4_K i Q4_1 w konwerterze

![T14: Kwantyzacja Q4_K i Q4_1 w konwerterze](foldl--chatllm.cpp/t14.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`7f732742c182`](https://github.com/foldl/chatllm.cpp/commit/7f732742c1823cd8155d1d8cc2e84371ffdb0a58) Q4_1 w `convert.py`, [`de5634d8805d`](https://github.com/foldl/chatllm.cpp/commit/de5634d8805d7860f77c7fb77e63716d216f67bf) pierwsze Q4_K, [`8ca8acc0baa2`](https://github.com/foldl/chatllm.cpp/commit/8ca8acc0baa2ebd771066b895cf8e8bd5cdd4ced) `torch.jit`, [`cfc43efc2d46`](https://github.com/foldl/chatllm.cpp/commit/cfc43efc2d46383d713b428c2df5a7855cc61be1) siatka kroków w `torch.compile`, [`15e02c393eca`](https://github.com/foldl/chatllm.cpp/commit/15e02c393eca3187ca91838ee537ef6a2ce74529) pętla kroków, [`ef4400526335`](https://github.com/foldl/chatllm.cpp/commit/ef4400526335e3309cd47f03e9602a21ed66e56f) wersja poprawiona, [`9f55e4f1c9e0`](https://github.com/foldl/chatllm.cpp/commit/9f55e4f1c9e0b744b11d88cc3e72af5c5051b533) porcje bloków, [`f76dcbaed56b`](https://github.com/foldl/chatllm.cpp/commit/f76dcbaed56b8af97208c86089aea7cfe07880d7) `-tt` i większe porcje, [`60fad005f438`](https://github.com/foldl/chatllm.cpp/commit/60fad005f438cb5c66f168cafb24f064bd1c0e3b) fallback dla wymiarów niepodzielnych przez 256, [`07144a81fd5e`](https://github.com/foldl/chatllm.cpp/commit/07144a81fd5e6263019bfafb99c43b0611f83332) dekwantyzacja checkpointów FP8 |
| PR | Brak (commity bezpośrednio na `master`) |
| unpolar | **brak**: typy poniżej Q8_0 są w unpolar zakazane |

**Problem.** Konwerter w Pythonie umiał Q8_0 i Q4_0. Q4_K (256 wag w bloku, 4,5 bita na wagę, skale 6-bitowe) i Q4_1 wymagały portu algorytmów z ggml.

**Mechanizm.**
- **Q4_1** ([`7f732742c182`](https://github.com/foldl/chatllm.cpp/commit/7f732742c1823cd8155d1d8cc2e84371ffdb0a58)): blok 32 wag ma skalę F16, minimum F16 i 16 B półbajtów. Komentarz: „equivalent to ggml_quantize_q4_1 in ggml.c”.
- **Q4_K** to port `make_qkx2_quants` i `quantize_row_q4_K_ref`. Szuka ważoną metodą najmniejszych kwadratów najlepszej pary (skala, minimum) w 20 krokach dla każdego podbloku 32 wag. Kolejne wersje:
  - [`de5634d8805d`](https://github.com/foldl/chatllm.cpp/commit/de5634d8805d7860f77c7fb77e63716d216f67bf): pętla w Pythonie, „too slow with Python”;
  - [`8ca8acc0baa2`](https://github.com/foldl/chatllm.cpp/commit/8ca8acc0baa2ebd771066b895cf8e8bd5cdd4ced): „torch.jit: runnable, but still slow.”;
  - [`cfc43efc2d46`](https://github.com/foldl/chatllm.cpp/commit/cfc43efc2d46383d713b428c2df5a7855cc61be1): cała siatka kroków naraz w `torch.compile` („co-authored by gemini-3.5 flash”);
  - [`15e02c393eca`](https://github.com/foldl/chatllm.cpp/commit/15e02c393eca3187ca91838ee537ef6a2ce74529): pętla kroków z `torch.where`, komentarz „torch.compile fuses this completely, meaning the memory footprint stays strictly bounded at [N_sub, 32]”;
  - [`ef4400526335`](https://github.com/foldl/chatllm.cpp/commit/ef4400526335e3309cd47f03e9602a21ed66e56f): poprawny punkt startowy, warunek `D > 0`, rekonstrukcja z zapisanym `d` w F16 („more accurate; less memory”, „co-authored by deepseek-v4”);
  - [`9f55e4f1c9e0`](https://github.com/foldl/chatllm.cpp/commit/9f55e4f1c9e0b744b11d88cc3e72af5c5051b533) i [`f76dcbaed56b`](https://github.com/foldl/chatllm.cpp/commit/f76dcbaed56b8af97208c86089aea7cfe07880d7): porcje po 8192 × 64 bloków.

**Efekt.** Commity i PR nie podają czasów ani pomiarów RAM. Interpretacja z kształtów tensorów: tymczasowy tensor siatki to 80 B na element kwantyzowanego tensora, pętla kroków 4 B, a porcje ograniczają go do 512 MiB niezależnie od rozmiaru tensora.

**Koszty i ograniczenia.**
- Wynik nadal różni się od referencji ggml: 20 zamiast 21 kroków szukania i `64/max` zamiast `63/max` dla minimów.
- Q4_K z konwertera jest więc trochę inne niż Q4_K z `--re_quantize q4_k`, które woła kod C ggml.
- Wymaga działającego `torch.compile`.

**Jak przenieść do innych silników.** Dla kwantyzacji w Pythonie:
- przetwarzać tensor porcjami bloków (pamięć ograniczona niezależnie od rozmiaru tensora);
- iterować po krokach szukania zamiast materializować siatkę;
- sprawdzać wynik bajt w bajt z referencją C.

**Przydatność dla unpolar.** Brak. unpolar używa tylko Q8_0, a typy niższe są wykluczone (D20 MODEL-04).

### T15. Custom ops: wielowątkowość i zamiana na operatory wbudowane

![T15: Custom ops: wielowątkowość i zamiana na operatory wbudowane](foldl--chatllm.cpp/t15.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`de02b5a6bca3`](https://github.com/foldl/chatllm.cpp/commit/de02b5a6bca304feb0aa29969a416c3a5ff01d1c) RoPE `ntk-mixed` na wszystkich wątkach, [`792b899aae13`](https://github.com/foldl/chatllm.cpp/commit/792b899aae135fc9085273177737520d2ab066b3) ALiBi jako custom op, [`069307c7872d`](https://github.com/foldl/chatllm.cpp/commit/069307c7872da9537f02f07fb6709759008245fc) LongRoPE, `simple_norm` i sigmoid jako operatory wbudowane, [`d0431e2d1962`](https://github.com/foldl/chatllm.cpp/commit/d0431e2d1962715c15393359917720a59729fb2c) ALiBi przez `soft_max_ext` („GPU ready”), [`533d402f9043`](https://github.com/foldl/chatllm.cpp/commit/533d402f9043013f43746ea0eda7b6b7f7d5dc5b) sigmoid wbudowany w głowicy klasyfikacji, [`d6213b03e7cf`](https://github.com/foldl/chatllm.cpp/commit/d6213b03e7cfafd1aa0cd9641d8c7b49694ab01a) kernel sigmoid dla Vulkana, [`e0e7374db1c3`](https://github.com/foldl/chatllm.cpp/commit/e0e7374db1c3b5f85bff4c9d9fe30fd39fef531c) `ggml::randn` bez wejść, [`7950318c8773`](https://github.com/foldl/chatllm.cpp/commit/7950318c87731aca2d19ba50c44f540ce559502e) `ggml_rope_multi_inplace`, [`b0ef6608fc42`](https://github.com/foldl/chatllm.cpp/commit/b0ef6608fc42c799b083789a404c4d05e0532151) przywrócenie łatki po synchronizacji, [`74a4c37ef173`](https://github.com/foldl/chatllm.cpp/commit/74a4c37ef17352b15b1bf054b34fc6314357504a) parametry F32 zamiast F16 („CPU friendly”) |
| PR | Brak (commity bezpośrednio na `master`) |
| unpolar | **brak**: graf `qwen35` w llama.cpp używa operatorów wbudowanych |

**Problem.** Do 2025-02 ChatLLM implementował wiele operacji jako `ggml_map_custom*`: warianty RoPE, ALiBi, sigmoid, normalizacje.
- Taki operator dostaje `n_tasks`. Przy `1` liczy go jeden wątek.
- Backendy GPU nie wspierają operatorów custom, więc scheduler przenosi je na CPU i kopiuje dane w obie strony.
- docs/gpu.md: „If hidden layers of a model use custom operators, then GPU acceleration is unavailable.”

**Mechanizm.**
- **Wątki.** [`de02b5a6bca3`](https://github.com/foldl/chatllm.cpp/commit/de02b5a6bca304feb0aa29969a416c3a5ff01d1c) zmienił `n_tasks` z `1` na `GGML_N_TASKS_MAX` dla RoPE BlueLM. Kernel dzieli wiersze przez `ith/nth`.
- **Zamiana na operatory wbudowane.** [`069307c7872d`](https://github.com/foldl/chatllm.cpp/commit/069307c7872da9537f02f07fb6709759008245fc) i [`d0431e2d1962`](https://github.com/foldl/chatllm.cpp/commit/d0431e2d1962715c15393359917720a59729fb2c):
  - LongRoPE to `rope_ext` z tensorem `freq_factors` w każdej warstwie;
  - `simple_norm` to `rms_norm` i `scale`;
  - sigmoid to `ggml_sigmoid`;
  - ALiBi to `soft_max_ext` z maską `max_length × max_length` i `max_bias = 8`.
- **Brakujące operatory na backendach.**
  - Vulkan dostał lokalny kernel sigmoid ([`d6213b03e7cf`](https://github.com/foldl/chatllm.cpp/commit/d6213b03e7cfafd1aa0cd9641d8c7b49694ab01a)), później zastąpiony upstreamowym.
  - Dekoder SNAC (TTS) dostał źródło szumu bez wejść, `ggml::randn` ([`e0e7374db1c3`](https://github.com/foldl/chatllm.cpp/commit/e0e7374db1c3b5f85bff4c9d9fe30fd39fef531c)). Zniknęło przez to wymuszenie „SNAC is always on CPU due to custom ops are used.”
- **RoPE in-place.** `ggml_rope_multi_inplace` ([`7950318c8773`](https://github.com/foldl/chatllm.cpp/commit/7950318c87731aca2d19ba50c44f540ce559502e)) dodaje wariant in-place dla M-RoPE, bo `RoPESelfAttention` zakłada in-place („CAUTION: **inplace** operation is assumed for k & q.”). Łatkę zgubiła synchronizacja [`83ade88f40b0`](https://github.com/foldl/chatllm.cpp/commit/83ade88f40b07131ab64f441b41e8503062b7ab7), a przywrócił ją [`b0ef6608fc42`](https://github.com/foldl/chatllm.cpp/commit/b0ef6608fc42c799b083789a404c4d05e0532151).

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.**
- Maska ALiBi to `max_length² × 4 B` na warstwę. Interpretacja: 64 MiB na warstwę przy 4096 tokenach.
- Interpretacja z kodu: custom op ALiBi z [`792b899aae13`](https://github.com/foldl/chatllm.cpp/commit/792b899aae135fc9085273177737520d2ab066b3) nie korzystał z `ith/nth`, więc każdy wątek liczył cały tensor.
- W HEAD zostało kilkanaście operatorów custom, m.in. RoPE dla ChatGLM1, QWen v1 i BlueLM, `randn` i `xielu`. Modele z nimi liczą część grafu na CPU.

**Jak przenieść do innych silników.**
- Operator custom w ggml odcina model od GPU i, przy `n_tasks = 1`, od wielu wątków.
- Przed dodaniem takiego operatora sprawdzić, czy da się go złożyć z wbudowanych, nawet kosztem pamięci (maska ALiBi).
- Jeśli nie, ustawić `GGML_N_TASKS_MAX` i dzielić pracę po `ith/nth`.

**Przydatność dla unpolar.** Brak. Ścieżka `qwen35` w llama.cpp nie ma operatorów custom. Lekcja o `n_tasks` dotyczy własnych operatorów, gdyby `BasalRuntime` je dodał.

### T16. Przedłużanie kontekstu i zapis sesji KV

![T16: Przedłużanie kontekstu i zapis sesji KV](foldl--chatllm.cpp/t16.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`28c26543fe5b`](https://github.com/foldl/chatllm.cpp/commit/28c26543fe5bf9a26f4cdaf9cad7d9b467e5cc15) metoda `shift`, [`a0073be8ab69`](https://github.com/foldl/chatllm.cpp/commit/a0073be8ab692bf748f7655ab7cfd453c9c19abb) porządki w restarcie, [`30dad89c822a`](https://github.com/foldl/chatllm.cpp/commit/30dad89c822a7c7523a4b71a3db755c81ca4cb9f) zapis i odczyt sesji, [`2619cbba4902`](https://github.com/foldl/chatllm.cpp/commit/2619cbba4902bee44408ddfab177713a77eb30f5) ponowna implementacja po przejściu na backendy |
| PR | Brak (commity bezpośrednio na `master`) |
| unpolar | **brak**: jeden element na wywołanie mieści się w `n_ctx`, a zapis stanu sekwencji na iOS jest wykluczony |

**Problem.** Czat przekracza kontekst, a długi system prompt (np. z opisem narzędzi) kosztuje długi prefill przy każdym starcie.

**Mechanizm.**
- **Strategie przy pełnym kontekście** (`--extending`):
  - `restart` (domyślna) koduje od nowa historię do ok. połowy kontekstu i generuje odpowiedź od początku: „RUN OUT OF CONTEXT. Let me forget something and try again...”;
  - `shift` przez `shift_memory(keep)` kopiuje ostatnie `keep` wierszy K i V na początek cache i kontynuuje bez prefillu; pozycje rosną dalej, a K zapisane po RoPE nie wymaga ponownej rotacji;
  - `none` kończy odpowiedź.
- **Tryb czatu.** `encode_history(..., incremental=true)` koduje tylko nowe wiadomości, więc kolejne tury reużywają KV cache.
- **Zapis sesji** (`--save_session N FILE`, `--load_session FILE`) zapisuje:
  1. nagłówek `CHATLLM-SESSION`;
  2. historię;
  3. `type`, `n_past`, `n_past_offset`;
  4. surowe `k_cache` i `v_cache` każdej warstwy.
- Po wczytaniu liczony jest tylko prefill nowych wiadomości. Wersja z [`2619cbba4902`](https://github.com/foldl/chatllm.cpp/commit/2619cbba4902bee44408ddfab177713a77eb30f5) kopiuje cache przez hosta, więc działa też dla cache na GPU.

**Efekt.** Commity i PR nie podają pomiarów. docs/tool_calling.md: „Since tools for ChatGLM3/GLM-4 are encoded in system prompt which results a very long prompt, causing a large delay before generating the first output. Saving the session and reload it later can eliminate such delay.”

**Koszty i ograniczenia.**
- Plik sesji ma rozmiar całego zaalokowanego cache, nie tylko `n_past` wierszy.
- Pasuje tylko do tego samego modelu, `max_length` i typu cache.
- Interpretacja z kodu (niesprawdzona): ścieżka `shift` liczy indeks zapisu od `n_past` z doliczonym przesunięciem, więc może nie działać zgodnie z zamiarem. Partial cache SWA ignoruje przesunięcie.

**Jak przenieść do innych silników.**
- Zapis sesji to najprostszy prefix caching dla jednego użytkownika.
- Warto zapisywać tylko `n_past` wierszy i sumę kontrolną konfiguracji.
- `shift` bez ponownej rotacji wymaga cache K po RoPE.

**Przydatność dla unpolar.** Brak.
- Prompt elementu to do ok. 1 000 tokenów w `n_ctx` 1 024, a kontekst nie przepełnia się w ramach elementu.
- Zapisany stan sekwencji na iOS jest wykluczony (PERF-08).
- Reużycie stanu elementu dla pytań unpolar ma już przez `llama_memory_seq_cp`.

### T17. Rozproszona inferencja przez RPC z kompresją LZ4

![T17: Rozproszona inferencja przez RPC z kompresją LZ4](foldl--chatllm.cpp/t17.svg)

| | |
| --- | --- |
| Kategoria | `parallelism` |
| Commity | [`2b0819c7fe5b`](https://github.com/foldl/chatllm.cpp/commit/2b0819c7fe5bb564f11bd9662e946dc809cb0d83) rozproszona inferencja (`--serve_rpc`, `--rpc_endpoints`), [`64bb134eb1c2`](https://github.com/foldl/chatllm.cpp/commit/64bb134eb1c2708e2078ad1a12661ede418201d8) `RPC_CMD_HELLO` i opóźniona rejestracja urządzeń, [`4fcaf499475f`](https://github.com/foldl/chatllm.cpp/commit/4fcaf499475f3274496c83bcddd6542a97a546ff) kompresja LZ4, [`0b30f9c61440`](https://github.com/foldl/chatllm.cpp/commit/0b30f9c6144060c990dd9c3c20096fc81e7303cc) ładowanie tensora z pliku po stronie serwera, [`1c6a0677f7ea`](https://github.com/foldl/chatllm.cpp/commit/1c6a0677f7eac259574523242f41c7c386b1fc68) rejestracja przywrócona po synchronizacji |
| PR | Brak (commity bezpośrednio na `master`) |
| unpolar | **brak**: inference poza urządzeniem jest wykluczone |

**Problem.** Model większy niż pamięć jednej maszyny.

**Mechanizm.**
- **Serwer.** Każdy serwer RPC to jedno urządzenie ggml („Each RPC server corresponds to **a single** backend device.”).
- **Rejestracja.** Lokalna łatka w `ggml-rpc.cpp` ([`2b0819c7fe5b`](https://github.com/foldl/chatllm.cpp/commit/2b0819c7fe5bb564f11bd9662e946dc809cb0d83)) zwraca urządzenia RPC z `dev_list`, więc dostają zwykłe numery i `-ngl 1:all` kładzie na nich warstwy.
- **Kompresja.** [`4fcaf499475f`](https://github.com/foldl/chatllm.cpp/commit/4fcaf499475f3274496c83bcddd6542a97a546ff): `LZ4_compress_fast` z `GGML_RPC_LZ4_ACC 200` i 8-bajtowym nagłówkiem dla trzech wiadomości (`RPC_CMD_SET_TENSOR`, odpowiedź `RPC_CMD_GET_TENSOR`, `RPC_CMD_GRAPH_COMPUTE`), bez progu rozmiaru.
- **Ładowanie po stronie serwera.** [`0b30f9c61440`](https://github.com/foldl/chatllm.cpp/commit/0b30f9c6144060c990dd9c3c20096fc81e7303cc) („useful for RPC.”) pozwalał serwerowi czytać wagi z własnej kopii pliku. Nie został podłączony do loadera i zniknął w synchronizacji [`83ade88f40b0`](https://github.com/foldl/chatllm.cpp/commit/83ade88f40b07131ab64f441b41e8503062b7ab7).

**Efekt.** Commity, PR, docs/rpc.md: brak pomiarów.

**Koszty i ograniczenia.**
- Warstwy liczą się po kolei (`parallel = false`), a aktywacje przechodzą przez sieć na każdej granicy.
- Interpretacja: kompresja LZ4 i inny `HELLO` czynią protokół niezgodnym z upstreamowym `rpc-server`.
- W HEAD jest upstreamowy hash dla tensorów powyżej 10 MiB, ale ChatLLM nie podaje serwerowi `cache_dir`.
- Synchronizacja [`5528308acbae`](https://github.com/foldl/chatllm.cpp/commit/5528308acbaea6b0193db2bdbe2fc54eb0a0fdb1): „RPC is down (add to TODO list).”

**Jak przenieść do innych silników.**
- Kompresja ruchu RPC ma sens dla aktywacji F32 i opisu grafu; skwantyzowane wagi kompresują się słabo (interpretacja).
- Ładowanie wag po stronie serwera z lokalnej kopii pliku jest lepszym pomysłem niż wysyłanie ich przez sieć, ale wymaga podłączenia do loadera.

**Przydatność dla unpolar.** Brak (REQ-LOCAL-INFERENCE, REQ-NO-COLLECTION).

### T18. Multi-token prediction bez weryfikacji

![T18: Multi-token prediction bez weryfikacji](foldl--chatllm.cpp/t18.svg)

| | |
| --- | --- |
| Kategoria | `speculative-decoding` |
| Commity | [`edcc30625bce`](https://github.com/foldl/chatllm.cpp/commit/edcc30625bcec6f8c2acc016ec85cf1b5e5e4df8) modele Meta multi-token prediction |
| PR | Brak (commity bezpośrednio na `master`) |
| unpolar | **brak**: unpolar niczego nie generuje |

**Problem.** Checkpointy Meta „multi-token prediction” mają wspólny pień i kilka głów, każda przewiduje kolejną pozycję.

**Mechanizm.**
- `MultiPredModel::forward` (`models/llama.cpp`) liczy raz warstwy `0 … L−2`. Potem dla każdej z `N` głów (ostatnia warstwa i `extra_heads`, każda z własnym KV cache) liczy logity ostatniej pozycji.
- Pętla generowania próbkuje token z każdego wiersza logitów i przyjmuje wszystkie, bez kroku weryfikacji i bez wycofywania.
- Następny krok podaje `N` tokenów jako jedną porcję.
- Docs: „Tip: Use `--kv n_future_tokens N` to change number of future tokens, N = [1, 4].”

**Efekt.** Commit nie podaje pomiarów. Interpretacja: do `N` tokenów na przejście pnia.

**Koszty i ograniczenia.**
- To nie jest speculative decoding: głowy 2…N nie widzą tokenów próbkowanych tuż przed nimi, więc wyjście różni się od dekodowania token po tokenie, a jakość może spaść (interpretacja).
- Tylko ta rodzina checkpointów, tylko tryb completion.
- Warstwy MTP innych modeli (np. `mtp.*` w Qwen3.5) konwerter zapisuje, ale silnik ich nie używa.

**Jak przenieść do innych silników.** Głowy MTP dają zysk bez utraty jakości dopiero z weryfikacją: propozycje głów 2…N jako draft, sprawdzane w następnym przejściu (jak MTP w DeepSeek V3 w serwerach).

**Przydatność dla unpolar.** Brak.

### T19. Wyszukiwanie special tokenów drzewem prefiksowym

![T19: Wyszukiwanie special tokenów drzewem prefiksowym](foldl--chatllm.cpp/t19.svg)

| | |
| --- | --- |
| Kategoria | `serving-io` |
| Commity | [`79a56856abc8`](https://github.com/foldl/chatllm.cpp/commit/79a56856abc803d85265fd0abd9635114da77e4e) drzewo prefiksowe dla special tokenów |
| PR | Brak (commity bezpośrednio na `master`) |
| unpolar | **brak**: tokenizacja należy do llama.cpp, a special tokenów w `pico-t` jest mało |

**Problem.** `BPEProcessor2::DoEncode` szukał najbliższego special tokenu pętlą: dla każdego z `S` special tokenów `input.find` po całym pozostałym tekście, powtarzane po każdym znalezionym. Interpretacja: przy tysiącach special tokenów (kody audio OuteTTS, z tego samego dnia) to był widoczny koszt.

**Mechanizm.**
- `NearestKeywordSearcher` (`src/tokenizer.h`) buduje przy `Load` drzewo prefiksowe z posortowanymi dziećmi.
- `search` próbuje kolejne pozycje startowe i schodzi po drzewie z wyszukiwaniem binarnym. Dzieli tekst na pierwszym pełnym dopasowaniu.
- Mimo słowa „decoder” w temacie zmiana dotyczy kodowania tekstu.

**Efekt.** Commit nie podaje pomiarów.

**Koszty i ograniczenia.** Interpretacja z kodu: wartość dostaje tylko węzeł bez dzieci, więc special token będący prefiksem innego nie zostanie dopasowany samodzielnie. Semantyka zmienia się z „najbliższe wystąpienie dowolnego tokenu” na „pierwsza pozycja z pełnym dopasowaniem”.

**Jak przenieść do innych silników.** Dla tokenizerów z dużą liczbą special tokenów: jedno drzewo albo automat Aho-Corasick zamiast `find` dla każdego tokenu. Trzeba zachować dopasowania tokenów, które są prefiksami innych.

**Przydatność dla unpolar.** Brak. Tokenizacja elementu w llama.cpp nie jest znanym kosztem w modelu `item_ms` (M24R).

## Ślepe zaułki i regresje

- **Batchowanie prefillu SWA.**
  - [`5069c203347c`](https://github.com/foldl/chatllm.cpp/commit/5069c203347cef90207470b515cb7f15e7d3d4bd) („be faster when < Sliding window length”) liczył prompt jedną porcją, gdy mieścił się w oknie.
  - Dwa tygodnie później [`60b75a3b613d`](https://github.com/foldl/chatllm.cpp/commit/60b75a3b613d885ec5b732e6e188fd9e6c1f9116) go wycofał: „It is not easy to do batch processing. Revert it.”
  - Lekcja: układ cache, który działa tylko dla `qlen == 1`, blokuje każdy szybki prefill. Dopiero Partial cache i [`80cdc6c7a6d4`](https://github.com/foldl/chatllm.cpp/commit/80cdc6c7a6d417d839a77a4fe97d4de55d2ba80e) dopuściły porcje krótsze od okna.
- **Ring cache.** Najmniej pamięci, ale „naive (slow)”, bo co token zbierał całe okno przez `get_rows`. Był domyślny dwa dni (2024-01-16 – 01-18); kod usunięto w [`5b797e5e3fd1`](https://github.com/foldl/chatllm.cpp/commit/5b797e5e3fd11c2e8c014a340c80f3cf50b1cd70). Full cache był domyślny półtora miesiąca, potem zastąpił go Partial cache ([`94959ec5ca74`](https://github.com/foldl/chatllm.cpp/commit/94959ec5ca74487b7c484d977723b1993a8236f0)).
- **Kwantyzowane K na Vulkanie.**
  - [`d399b08e794b`](https://github.com/foldl/chatllm.cpp/commit/d399b08e794b63c138270959e05628dd9bee2eea) poprawił poprawność kosztem szybkości („Performance is bad. this is still a WIP.”).
  - Interpretacja z kodu: `cont` skwantyzowanego widoku wraca na CPU w każdym kroku także w HEAD.
- **Domyślne wyłączenie cache.** [`64cf82e3ce8c`](https://github.com/foldl/chatllm.cpp/commit/64cf82e3ce8ceb3d4c9f0eff70f4c58574d668e2) zainicjował `DisableCache::disabled = true` i wyłączył cache we wszystkich modelach. Naprawa przyszła tego samego dnia ([`b58627a6cf63`](https://github.com/foldl/chatllm.cpp/commit/b58627a6cf6380a868a714831bdcb425d491e562)).
- **Martwy tryb pamięci MLA.** Kod z [`aa19f6d51e1d`](https://github.com/foldl/chatllm.cpp/commit/aa19f6d51e1dc92c16abc077cce292eb5e05ad43) (2024-05) nie był osiągalny przez prawie dwa lata, do `-Os` w [`4eeb4560a3fc`](https://github.com/foldl/chatllm.cpp/commit/4eeb4560a3fc3836645859aadb1eb0f8f8e73b99) (2026-03).
- **Limit 5, potem 9 tokenów dla Qwen3.5.** Rekurencja rozwinięta w grafie wymusiła stały, mały rozmiar porcji ([`4b50c4c0bd8f`](https://github.com/foldl/chatllm.cpp/commit/4b50c4c0bd8f37f136f15ea2ff938bdd6c82a2fd), [`00700c954668`](https://github.com/foldl/chatllm.cpp/commit/00700c9546680e5ceda0cb214f79d8c7c6c54c06)). Usunął go dopiero chunking ([`45bd9d8c5b85`](https://github.com/foldl/chatllm.cpp/commit/45bd9d8c5b8541c9623691d855ee7c9bec5889aa)).
- **Q4_K w konwerterze.**
  - Siatka kroków w `torch.compile` ([`cfc43efc2d46`](https://github.com/foldl/chatllm.cpp/commit/cfc43efc2d46383d713b428c2df5a7855cc61be1)) materializowała tymczasowe tensory 20 razy większe niż dane (interpretacja z kształtów).
  - Następnego dnia [`15e02c393eca`](https://github.com/foldl/chatllm.cpp/commit/15e02c393eca3187ca91838ee537ef6a2ce74529) wrócił do pętli kroków.
  - Wersja z [`cfc43efc2d46`](https://github.com/foldl/chatllm.cpp/commit/cfc43efc2d46383d713b428c2df5a7855cc61be1) miała też błędy dokładności, poprawione w [`ef4400526335`](https://github.com/foldl/chatllm.cpp/commit/ef4400526335e3309cd47f03e9602a21ed66e56f).
- **Łatki ggml gubione przy synchronizacjach.**
  - [`7dbe68c30fa6`](https://github.com/foldl/chatllm.cpp/commit/7dbe68c30fa6c04f7d8df9ee01c4f2254fab1484) zgubił opóźnioną rejestrację urządzeń RPC; wróciła po dziesięciu miesiącach ([`1c6a0677f7ea`](https://github.com/foldl/chatllm.cpp/commit/1c6a0677f7eac259574523242f41c7c386b1fc68), „bring back RPC”).
  - [`83ade88f40b0`](https://github.com/foldl/chatllm.cpp/commit/83ade88f40b07131ab64f441b41e8503062b7ab7) zgubił implementację `ggml_rope_multi_inplace` w `ggml.c`; wróciła w [`b0ef6608fc42`](https://github.com/foldl/chatllm.cpp/commit/b0ef6608fc42c799b083789a404c4d05e0532151).
  - Ta sama synchronizacja zgubiła ładowanie tensorów z pliku po stronie serwera RPC ([`0b30f9c61440`](https://github.com/foldl/chatllm.cpp/commit/0b30f9c6144060c990dd9c3c20096fc81e7303cc)), które nigdy nie wróciło.
  - Lekcja: lokalne zmiany w vendorowanym kodzie potrzebują listy łatek i testu, który wykryje ich brak.
- **Przypinanie operacji do backendu.** [`70a6170287aa`](https://github.com/foldl/chatllm.cpp/commit/70a6170287aaf92f485d0341fab51f265ebd1c7a) przypinał każdą wspieraną operację do urządzenia warstwy. [`338c65ffe848`](https://github.com/foldl/chatllm.cpp/commit/338c65ffe84828a4b519c58d3d0ade831625fe0c) to wyłączył i w HEAD jest zakomentowane; commit nie podaje powodu.
- **`+moe_on_cpu` po refaktorze.** Interpretacja z kodu (niesprawdzona uruchomieniem): od [`2dee2b57186b`](https://github.com/foldl/chatllm.cpp/commit/2dee2b57186b8cac3bfc1e3d21b448868c511269) wagi ekspertów nie trafiają na CPU, bo powstają po usunięciu `CPUMover` ([T11. Eksperci MoE na CPU](#t11-eksperci-moe-na-cpu)).

## Lekcje dla innych silników

1. **Dla modeli z linear attention trzeba mieć ścieżkę blokową prefillu i mierzyć ją na każdym backendzie** ([T2. Chunked prefill Gated DeltaNet w Qwen3.5](#t2-chunked-prefill-gated-deltanet-w-qwen35)). Dotyczy silników lokalnych i mobilnych z modelami hybrydowymi. Forma blokowa zamienia pracę wektorową na GEMM. Fuzowany kernel rekurencyjny nie musi być szybszy na CPU. Warunek: dokładność obu ścieżek trzeba porównać na tych samych promptach.
2. **Stan rekurencyjny może być największą pozycją pamięci przy małych modelach** ([T7. Stan rekurencyjny Gated DeltaNet w F16](#t7-stan-rekurencyjny-gated-deltanet-w-f16)). Przechowywanie w F16 z rzutowaniem na czas grafu połowi ją. Dotyczy urządzeń z twardym limitem pamięci. Warunek: zapisany test dryfu na długich promptach.
3. **Liniowy bufor z zapasem bije ring buffer, gdy backend nie umie czytać pierścienia** ([T4. Sliding-window KV cache: od Ring i Full do Partial cache](#t4-sliding-window-kv-cache-od-ring-i-full-do-partial-cache)). Odczyt widokiem bez kopii, rzadkie przesunięcie amortyzowane zapasem. Dotyczy silników lokalnych dla modeli z SWA.
4. **Przed kwantyzacją cache trzeba sprawdzić obsługę operacji na permutowanych, skwantyzowanych widokach w każdym backendzie** ([T5. Wybór typu KV cache i kwantyzacja samego K](#t5-wybór-typu-kv-cache-i-kwantyzacja-samego-k)). Inaczej scheduler cicho przeniesie je na CPU. Dotyczy silników na ggml z Vulkanem i innymi backendami GPU.
5. **Operatory custom wyłączają GPU i, przy `n_tasks = 1`, wątki** ([T15. Custom ops: wielowątkowość i zamiana na operatory wbudowane](#t15-custom-ops-wielowątkowość-i-zamiana-na-operatory-wbudowane)). Lepiej złożyć operację z wbudowanych. Dotyczy wszystkich silników na ggml.
6. **Fork ggml wymaga listy łatek i testów, które wykryją ich zgubienie przy synchronizacji** ([T17. Rozproszona inferencja przez RPC z kompresją LZ4](#t17-rozproszona-inferencja-przez-rpc-z-kompresją-lz4), [T15. Custom ops: wielowątkowość i zamiana na operatory wbudowane](#t15-custom-ops-wielowątkowość-i-zamiana-na-operatory-wbudowane)). Dotyczy silników, które vendorują ggml (ChatLLM, Betelgeuse, inne forki llama.cpp).
7. **Wagi i KV cache przydzielać na poziomie warstwy, embedding i głowicę traktować jako osobne pseudo-warstwy, a przed głowicą wycinać ostatni token** ([T1. Rozmieszczanie warstw na urządzeniach: scheduler ggml i alokator na warstwę](#t1-rozmieszczanie-warstw-na-urządzeniach-scheduler-ggml-i-alokator-na-warstwę)). Dotyczy silników z podziałem na kilka urządzeń.
8. **Wybór `mmap` czy `fread` zależy od tego, jak platforma liczy pamięć procesu** ([T12. Ładowanie wag przez fread do buforów backendu zamiast mmap](#t12-ładowanie-wag-przez-fread-do-buforów-backendu-zamiast-mmap)). Na iOS tylko `mmap` utrzymuje zmapowane wagi poza `phys_footprint`.

## Metodologia i ograniczenia

- Historia główna (`git log --first-parent`) do HEAD [`1898550e5b73`](https://github.com/foldl/chatllm.cpp/commit/1898550e5b732a960f501cff3e748f536c6b6633); jednostką jest commit squash albo zmergowany pull request. ChatLLM.cpp prawie nie używa PR-ów: wszystkie przeczytane commity poza [`9f9a4b0d3747`](https://github.com/foldl/chatllm.cpp/commit/9f9a4b0d374736fa7b47c0908ef627b6cefeb863) (PR #115) to bezpośrednie commity na `master`.
- Pominięte automatycznie: 83 commity zmieniające tylko docs, CI lub testy. Pozostałe 745 przejrzane po temacie i katalogach. Treść commit messages przeszukana dodatkowo pod kątem słów o wydajności, bo tematy są krótkie.
- Przeczytane w całości (diff i opis): 94 z 94 kandydatów, w tym jeden commit tylko z docs ([`dc31313a446d`](https://github.com/foldl/chatllm.cpp/commit/dc31313a446d7ff4295fd284ab6335819d71d22e)). Z gałęzi `gpu` scalonej w [`c45c7e13895a`](https://github.com/foldl/chatllm.cpp/commit/c45c7e13895a0f3768f3815476651cc46120599c) cytowany jest też [`9a167e8819b5`](https://github.com/foldl/chatllm.cpp/commit/9a167e8819b55b481bf4ec73ad9014e04044fe1b), spoza historii głównej.
- Czego analiza nie obejmuje:
  - 13 synchronizacji ggml z llama.cpp przeczytano tylko w części należącej do ChatLLM (zmiany poza `ggml/`, utracone łatki). Optymalizacje upstreamu opisze analiza llama.cpp.
  - Kod `convert.py` jest w Pythonie i działa offline.
- Pomiary: żaden commit, PR ani plik w `docs/` nie podaje liczby czasu, przepustowości ani pamięci. Wszystkie liczby w raporcie to stałe z kodu, arytmetyka z rozmiarów tensorów (oznaczona jako interpretacja) albo dane z profilu unpolar.
- Do oceny dla unpolar sprawdzono pliki llama.cpp w tagu b12110: `src/models/delta-net-base.cpp`, `src/llama-context.cpp`, `src/llama-model.cpp`, `ggml/src/ggml-cpu/ops.cpp`. Wymiary Qwen3.5-0.8B w T7 to założenie, które zgadza się co do bajta z budżetem D29.
- Profil unpolar pochodzi z `unpolar-architecture` @ `7d286c8` (2026-12-03), czyli dzień przed analizą.

## Wszystkie commity związane z wydajnością

| Data | Commit | Kategoria | Opis (z commita) | Technika |
| --- | --- | --- | --- | --- |
| 2026-10-20 | [`9f9a4b0d3747`](https://github.com/foldl/chatllm.cpp/commit/9f9a4b0d374736fa7b47c0908ef627b6cefeb863) | `memory` | fix(memory): eliminate memory leaks in Python bindings and inference pipeline (#115) | T12 |
| 2026-10-11 | [`45bd9d8c5b85`](https://github.com/foldl/chatllm.cpp/commit/45bd9d8c5b8541c9623691d855ee7c9bec5889aa) | `attention` | optimize qwen3.5 chunk processing | T2 |
| 2026-10-07 | [`c33592b14ef5`](https://github.com/foldl/chatllm.cpp/commit/c33592b14ef52c299c03a661d339433d5dee7104) | `attention` | optimize qwen3.5: chunk processing (baseline) | T2 |
| 2026-10-04 | [`5528308acbae`](https://github.com/foldl/chatllm.cpp/commit/5528308acbaea6b0193db2bdbe2fc54eb0a0fdb1) | `kernels` | sync ggml to llama.cpp @ 11fe02151f79c41d0d4af7da708755d73b9c0da6 | — |
| 2026-06-25 | [`13ac5f6f9d8a`](https://github.com/foldl/chatllm.cpp/commit/13ac5f6f9d8af5bbc70a561e5526aa59aa1c3f74) | `attention` | fix some models after fa is added. | T6 |
| 2026-06-22 | [`d2908609c72e`](https://github.com/foldl/chatllm.cpp/commit/d2908609c72eb95ec272a6ab44060355fba1f6ec) | `loading-startup` | make `load_tensors_only` faster | — |
| 2026-06-15 | [`f76dcbaed56b`](https://github.com/foldl/chatllm.cpp/commit/f76dcbaed56b8af97208c86089aea7cfe07880d7) | `quantization` | convert.py: add `-tt` | T14 |
| 2026-06-14 | [`9f55e4f1c9e0`](https://github.com/foldl/chatllm.cpp/commit/9f55e4f1c9e0b744b11d88cc3e72af5c5051b533) | `quantization` | support HT-MT2 moe | T14 |
| 2026-06-10 | [`961302ec40d2`](https://github.com/foldl/chatllm.cpp/commit/961302ec40d2fafd4c55a68ad49f31f3adead233) | `memory` | fix qwen: uses too much mem for video. | — |
| 2026-05-21 | [`ef4400526335`](https://github.com/foldl/chatllm.cpp/commit/ef4400526335e3309cd47f03e9602a21ed66e56f) | `quantization` | q4_k reworked: more accurate; less memory. | T14 |
| 2026-05-21 | [`60fad005f438`](https://github.com/foldl/chatllm.cpp/commit/60fad005f438cb5c66f168cafb24f064bd1c0e3b) | `quantization` | fix type fallback for q4_k | T13, T14 |
| 2026-05-21 | [`15e02c393eca`](https://github.com/foldl/chatllm.cpp/commit/15e02c393eca3187ca91838ee537ef6a2ce74529) | `quantization` | q4_k: reduce RAM usage | T14 |
| 2026-05-20 | [`cfc43efc2d46`](https://github.com/foldl/chatllm.cpp/commit/cfc43efc2d46383d713b428c2df5a7855cc61be1) | `quantization` | q4_k optimization. | T14 |
| 2026-05-19 | [`dc31313a446d`](https://github.com/foldl/chatllm.cpp/commit/dc31313a446d7ff4295fd284ab6335819d71d22e) | `kv-cache` | Ring cache is removed. | T4 |
| 2026-05-19 | [`74a4c37ef173`](https://github.com/foldl/chatllm.cpp/commit/74a4c37ef17352b15b1bf054b34fc6314357504a) | `hardware-backends` | CPU friendly | T15 |
| 2026-04-10 | [`80cdc6c7a6d4`](https://github.com/foldl/chatllm.cpp/commit/80cdc6c7a6d417d839a77a4fe97d4de55d2ba80e) | `kv-cache` | support gemma-4-e2b-it llm | T4 |
| 2026-04-03 | [`5b797e5e3fd1`](https://github.com/foldl/chatllm.cpp/commit/5b797e5e3fd11c2e8c014a340c80f3cf50b1cd70) | `kv-cache` | fix misaligned mem access in `swa`  for gpu. | T4 |
| 2026-03-31 | [`cb9b44499fad`](https://github.com/foldl/chatllm.cpp/commit/cb9b44499fadf65ac8b491052e2eeb8fe867e673) | `attention` | initial support of flash attention. (full attention only) | T6 |
| 2026-03-10 | [`4eeb4560a3fc`](https://github.com/foldl/chatllm.cpp/commit/4eeb4560a3fc3836645859aadb1eb0f8f8e73b99) | `kv-cache` | save ram: qwen3.5 & mla support f16 cache and new `-Os` option | T7, T8 |
| 2026-03-09 | [`f82477b50825`](https://github.com/foldl/chatllm.cpp/commit/f82477b50825d30cb20102826ed1cae33fa26655) | `kernels` | sync ggml to llama.cpp @ ae87863dc10f659a0094450655cccae96609dd33 | — |
| 2026-03-09 | [`8ca8acc0baa2`](https://github.com/foldl/chatllm.cpp/commit/8ca8acc0baa2ebd771066b895cf8e8bd5cdd4ced) | `quantization` | torch.jit: runnable, but still slow. | T14 |
| 2026-03-06 | [`4b50c4c0bd8f`](https://github.com/foldl/chatllm.cpp/commit/4b50c4c0bd8f37f136f15ea2ff938bdd6c82a2fd) | `attention` | support qwen3.5 dense (text only) | T2 |
| 2026-03-06 | [`00700c954668`](https://github.com/foldl/chatllm.cpp/commit/00700c9546680e5ceda0cb214f79d8c7c6c54c06) | `attention` | support `num_v_heads != num_k_heads` and visual | T2 |
| 2026-02-01 | [`1c6a0677f7ea`](https://github.com/foldl/chatllm.cpp/commit/1c6a0677f7eac259574523242f41c7c386b1fc68) | `parallelism` | bring back RPC: delayed registering of devices. | T17 |
| 2026-01-10 | [`b58627a6cf63`](https://github.com/foldl/chatllm.cpp/commit/b58627a6cf6380a868a714831bdcb425d491e562) | `kv-cache` | cache, cache. | T9 |
| 2026-01-10 | [`64cf82e3ce8c`](https://github.com/foldl/chatllm.cpp/commit/64cf82e3ce8ceb3d4c9f0eff70f4c58574d668e2) | `kv-cache` | rag models don't need kv cache | T9 |
| 2025-12-31 | [`e16d9150caf4`](https://github.com/foldl/chatllm.cpp/commit/e16d9150caf4f099e2adac0996b7498243da0dca) | `quantization` | `re-quantize`: moe models | T13 |
| 2025-12-25 | [`964217eda825`](https://github.com/foldl/chatllm.cpp/commit/964217eda825669d28cc44b3d83d831cb736da69) | `kernels` | sync ggml to llama @ ed759777178e7a30d064b81e35d1fc320bf3970b | — |
| 2025-12-10 | [`07144a81fd5e`](https://github.com/foldl/chatllm.cpp/commit/07144a81fd5e6263019bfafb99c43b0611f83332) | `quantization` | support fp8 models; upload 1 model. | T14 |
| 2025-11-19 | [`f0282b55defc`](https://github.com/foldl/chatllm.cpp/commit/f0282b55defc128883fd1f83cbb0d3efd8008be6) | `kernels` | sync ggml to llama @ b8595b16e69e3029e06be3b8f6635f9812b2bc3f | — |
| 2025-10-31 | [`2dee2b57186b`](https://github.com/foldl/chatllm.cpp/commit/2dee2b57186b8cac3bfc1e3d21b448868c511269) | `memory` | support megrez2 | T11 |
| 2025-09-23 | [`4c026647ca64`](https://github.com/foldl/chatllm.cpp/commit/4c026647ca64af3f18e6dfe30219000aac2317ae) | `hardware-backends` | support qwen-vl-2.5; and avoid in-place operations. | T1 |
| 2025-08-13 | [`b0ef6608fc42`](https://github.com/foldl/chatllm.cpp/commit/b0ef6608fc42c799b083789a404c4d05e0532151) | `build` | restore modification on ggml.c | T15 |
| 2025-08-07 | [`152dbce8e0bc`](https://github.com/foldl/chatllm.cpp/commit/152dbce8e0bc8e479abc81af1c7904e7f306866a) | `kernels` | sync ggml to llama @ 5fd160bbd9d70b94b5b11b0001fd7f477005e4a0 | — |
| 2025-07-15 | [`d5af436cf8db`](https://github.com/foldl/chatllm.cpp/commit/d5af436cf8db2ac608881666a00a6e75676b201a) | `loading-startup` | distributed model loaders; initial support of exaone-4.0 | — |
| 2025-07-06 | [`83ade88f40b0`](https://github.com/foldl/chatllm.cpp/commit/83ade88f40b07131ab64f441b41e8503062b7ab7) | `kernels` | ggml sync (llama.cpp @ a0374a67e2924f2e845cdc59dd67d9a44065a89c) | — |
| 2025-06-26 | [`29394d69bf4f`](https://github.com/foldl/chatllm.cpp/commit/29394d69bf4f27439dcb172ea350c9b27315f021) | `cpu-overhead` | debugging & optimization | — |
| 2025-06-05 | [`79a56856abc8`](https://github.com/foldl/chatllm.cpp/commit/79a56856abc803d85265fd0abd9635114da77e4e) | `cpu-overhead` | fix speaker; optimize decoder for special tokens. | T19 |
| 2025-06-03 | [`f4fe730b2520`](https://github.com/foldl/chatllm.cpp/commit/f4fe730b2520e63edfea0732e2b55759673d1038) | `memory` | `-ngl` can now be specified for different models | T1 |
| 2025-05-27 | [`d399b08e794b`](https://github.com/foldl/chatllm.cpp/commit/d399b08e794b63c138270959e05628dd9bee2eea) | `kv-cache` | fix k_cache quantization for Vulkan. | T5 |
| 2025-05-27 | [`884921b39aba`](https://github.com/foldl/chatllm.cpp/commit/884921b39aba82c13d5ebd24a29e830f1677729c) | `kv-cache` | k_cache cache quantization. | T5 |
| 2025-05-22 | [`de5634d8805d`](https://github.com/foldl/chatllm.cpp/commit/de5634d8805d7860f77c7fb77e63716d216f67bf) | `quantization` | WIP: q4_k quantization. | T14 |
| 2025-05-21 | [`537b4159f7a8`](https://github.com/foldl/chatllm.cpp/commit/537b4159f7a88ab516fd575270d96996125d4c6c) | `quantization` | add `--re-quantize`, and now `-` and `_` are the same in command line. | T13 |
| 2025-05-20 | [`e0e7374db1c3`](https://github.com/foldl/chatllm.cpp/commit/e0e7374db1c3b5f85bff4c9d9fe30fd39fef531c) | `hardware-backends` | new op `ggml::randn`; SNAC better compatible with GPU | T15 |
| 2025-04-23 | [`7dbe68c30fa6`](https://github.com/foldl/chatllm.cpp/commit/7dbe68c30fa6c04f7d8df9ee01c4f2254fab1484) | `kernels` | ggml sync to https://github.com/ggml-org/llama.cpp/tree/658987cfc9d752dca7758987390d5fb1a7a0a54a | — |
| 2025-03-31 | [`7950318c8773`](https://github.com/foldl/chatllm.cpp/commit/7950318c87731aca2d19ba50c44f540ce559502e) | `kernels` | add `ggml_rope_multi_inplace` | T15 |
| 2025-03-18 | [`ed24cd5361c5`](https://github.com/foldl/chatllm.cpp/commit/ed24cd5361c5986c9654628a5b0a4d5853c58f88) | `batching-scheduling` | new option: `batch_size` | T3 |
| 2025-03-15 | [`44e85e384d63`](https://github.com/foldl/chatllm.cpp/commit/44e85e384d6386b3b8bc85950b7d97fd8b694c25) | `kv-cache` | start work on customizing cache dtype | T5 |
| 2025-03-08 | [`0b30f9c61440`](https://github.com/foldl/chatllm.cpp/commit/0b30f9c6144060c990dd9c3c20096fc81e7303cc) | `parallelism` | add `ggml_backend_tensor_set_from_object_t` | T17 |
| 2025-03-04 | [`4fcaf499475f`](https://github.com/foldl/chatllm.cpp/commit/4fcaf499475f3274496c83bcddd6542a97a546ff) | `parallelism` | add LZ4 to RPC backend | T17 |
| 2025-03-01 | [`64bb134eb1c2`](https://github.com/foldl/chatllm.cpp/commit/64bb134eb1c2708e2078ad1a12661ede418201d8) | `parallelism` | RPC: say HELLO | T17 |
| 2025-02-25 | [`d6213b03e7cf`](https://github.com/foldl/chatllm.cpp/commit/d6213b03e7cfafd1aa0cd9641d8c7b49694ab01a) | `hardware-backends` | vulkan: add sigmoid | T15 |
| 2025-02-25 | [`338c65ffe848`](https://github.com/foldl/chatllm.cpp/commit/338c65ffe84828a4b519c58d3d0ade831625fe0c) | `kernels` | ggml: synced to 651adf4b6675339465179b81b194d98cc14704d6 | — |
| 2025-02-21 | [`2b0819c7fe5b`](https://github.com/foldl/chatllm.cpp/commit/2b0819c7fe5bb564f11bd9662e946dc809cb0d83) | `parallelism` | implement distributed inference | T17 |
| 2025-02-20 | [`0561d5196dfd`](https://github.com/foldl/chatllm.cpp/commit/0561d5196dfd3d1af1e424971efe82f40b80ec10) | `hardware-backends` | use api from `ggml_backend` to decouple from backends | T1 |
| 2025-02-19 | [`7fd47f10aa46`](https://github.com/foldl/chatllm.cpp/commit/7fd47f10aa46a8943ec107f125c18ea5f97000ae) | `memory` | MoE CPU offloading | T11 |
| 2025-02-18 | [`d0431e2d1962`](https://github.com/foldl/chatllm.cpp/commit/d0431e2d1962715c15393359917720a59729fb2c) | `hardware-backends` | ALiBi now uses built-in operators (GPU ready) | T15 |
| 2025-02-18 | [`66297430c57b`](https://github.com/foldl/chatllm.cpp/commit/66297430c57b8fb1cfd3de48ed6cfcf898048446) | `hardware-backends` | fix issues related to `view_ops` | T1 |
| 2025-02-18 | [`069307c7872d`](https://github.com/foldl/chatllm.cpp/commit/069307c7872da9537f02f07fb6709759008245fc) | `hardware-backends` | remove some `ggml::map_custom..` | T15 |
| 2025-02-17 | [`e7b3856800d1`](https://github.com/foldl/chatllm.cpp/commit/e7b3856800d17b9499bcc3927dff275a23a0f38f) | `kernels` | ggml: synced to 0f2bbe656473177538956d22b6842bcaa0449fab | — |
| 2025-02-11 | [`8e2c90b541e3`](https://github.com/foldl/chatllm.cpp/commit/8e2c90b541e3551c6fd32930765b7ee8ca59cfde) | `hardware-backends` | various fixed for GPU | T1 |
| 2025-02-10 | [`533d402f9043`](https://github.com/foldl/chatllm.cpp/commit/533d402f9043013f43746ea0eda7b6b7f7d5dc5b) | `hardware-backends` | add doc on gpu; Epilog on GPU; llama3.1 70b uploaded. | T1 |
| 2025-01-11 | [`45e2439d47f8`](https://github.com/foldl/chatllm.cpp/commit/45e2439d47f8ad87bbb053a6355b688629711fb1) | `tooling` | `GGML_PERF` removed | — |
| 2024-12-16 | [`2619cbba4902`](https://github.com/foldl/chatllm.cpp/commit/2619cbba4902bee44408ddfab177713a77eb30f5) | `kv-cache` | re-implement session saving/loading. | T16 |
| 2024-12-15 | [`b53c899381b9`](https://github.com/foldl/chatllm.cpp/commit/b53c899381b999503b3a7f74be39b17f076e0f24) | `hardware-backends` | more models works with vulkan: granite, minicpm, llama3.1, etc. | T1 |
| 2024-12-14 | [`70a6170287aa`](https://github.com/foldl/chatllm.cpp/commit/70a6170287aaf92f485d0341fab51f265ebd1c7a) | `hardware-backends` | vulkan looks better | T1 |
| 2024-12-11 | [`f87e5cc35e27`](https://github.com/foldl/chatllm.cpp/commit/f87e5cc35e2794bdc0b5f290b38d2d7c4e8eb65b) | `hardware-backends` | Vulkan works "sometimes". | T1 |
| 2024-12-11 | [`87fdbcc96030`](https://github.com/foldl/chatllm.cpp/commit/87fdbcc96030ef611f18a269d513a9816198a3e0) | `kernels` | ggml sync to `llama.cpp` (3d98b4cb226c3140bd1ae6c65ed126b7d90332fa) | — |
| 2024-08-28 | [`c45c7e13895a`](https://github.com/foldl/chatllm.cpp/commit/c45c7e13895a0f3768f3815476651cc46120599c) | `hardware-backends` | Merge branch 'gpu' | T1 |
| 2024-07-25 | [`6c76c3135371`](https://github.com/foldl/chatllm.cpp/commit/6c76c3135371fe5c3a8c04fd46ea50441131c81c) | `kernels` | ggml sync with llama.cpp (eddcb5238b2e09a37798b87cde1244017a194bcc) | — |
| 2024-07-14 | [`3abf7d2c2447`](https://github.com/foldl/chatllm.cpp/commit/3abf7d2c2447f2e9e7bf696c652abb907a398461) | `model-architecture` | update ggml; update MoE. | T10 |
| 2024-07-11 | [`edcc30625bce`](https://github.com/foldl/chatllm.cpp/commit/edcc30625bcec6f8c2acc016ec85cf1b5e5e4df8) | `speculative-decoding` | support Facebook multi-token prediction models | T18 |
| 2024-07-02 | [`f155e6cba2da`](https://github.com/foldl/chatllm.cpp/commit/f155e6cba2dac3d5d8f6f9008b7af3df2d58c565) | `loading-startup` | rewrite model loader. | T12 |
| 2024-07-01 | [`792b899aae13`](https://github.com/foldl/chatllm.cpp/commit/792b899aae135fc9085273177737520d2ab066b3) | `kernels` | convert `ggml_alibi` into a custom op. | T15 |
| 2024-06-11 | [`30dad89c822a`](https://github.com/foldl/chatllm.cpp/commit/30dad89c822a7c7523a4b71a3db755c81ca4cb9f) | `kv-cache` | save & load session | T16 |
| 2024-05-29 | [`7137693c3c32`](https://github.com/foldl/chatllm.cpp/commit/7137693c3c32ab1f9d0fa38027e617152db18df9) | `build` | fork ggml into project | — |
| 2024-05-25 | [`aa19f6d51e1d`](https://github.com/foldl/chatllm.cpp/commit/aa19f6d51e1dc92c16abc077cce292eb5e05ad43) | `kv-cache` | memory saving mode for Deepseek V2 | T8 |
| 2024-05-25 | [`a2c04fd415ab`](https://github.com/foldl/chatllm.cpp/commit/a2c04fd415ab34603f83caefee3258e672e1654e) | `model-architecture` | EFFECTIVE_EXPERTS_PER_TOK | T10 |
| 2024-05-16 | [`530afdf6a284`](https://github.com/foldl/chatllm.cpp/commit/530afdf6a284d316372f1b0301ec2254cf43e0bf) | `tooling` | add performance stat. | — |
| 2024-04-27 | [`17cbc2a124db`](https://github.com/foldl/chatllm.cpp/commit/17cbc2a124dbfebbf674c1faad35da595a9d9e09) | `kv-cache` | Phi3-mini 4k: use SWA | T4 |
| 2024-03-28 | [`912bacc9e474`](https://github.com/foldl/chatllm.cpp/commit/912bacc9e474eb4c175ca034cfe72c28a8ac48a1) | `model-architecture` | add support of Grok | T10 |
| 2024-03-25 | [`4fdccf34c520`](https://github.com/foldl/chatllm.cpp/commit/4fdccf34c5208d10059f66303e6053e8ba67bba1) | `kernels` | sync with `ggml` | — |
| 2024-03-13 | [`7f732742c182`](https://github.com/foldl/chatllm.cpp/commit/7f732742c1823cd8155d1d8cc2e84371ffdb0a58) | `quantization` | port q4_1 to convert.py | T14 |
| 2024-03-05 | [`94959ec5ca74`](https://github.com/foldl/chatllm.cpp/commit/94959ec5ca74487b7c484d977723b1993a8236f0) | `kv-cache` | `BaseSlidingWindowAttentionPartialCache` is now default impl for SWA | T4 |
| 2024-02-16 | [`39ce91365578`](https://github.com/foldl/chatllm.cpp/commit/39ce91365578dfff6ee3e0f6da692ba3a5d53b6b) | `kv-cache` | support of Qwen 1.5 | T4 |
| 2024-02-15 | [`60b75a3b613d`](https://github.com/foldl/chatllm.cpp/commit/60b75a3b613d885ec5b732e6e188fd9e6c1f9116) | `kv-cache` | Revert "be faster when ( Sliding window length" | T3 |
| 2024-01-31 | [`5069c203347c`](https://github.com/foldl/chatllm.cpp/commit/5069c203347cef90207470b515cb7f15e7d3d4bd) | `kv-cache` | be faster when ( Sliding window length | T3 |
| 2024-01-22 | [`262a08540222`](https://github.com/foldl/chatllm.cpp/commit/262a085402227c8c79505dfa30df955a5261ba9f) | `kv-cache` | fix BaseSlidingWindowAttentionFullCache | T3 |
| 2024-01-18 | [`72de787e020e`](https://github.com/foldl/chatllm.cpp/commit/72de787e020e7fa9bad95c67bc03cc74e3ace6ac) | `kv-cache` | add a FullCache implementation for Mixtral MoE | T4 |
| 2024-01-16 | [`e332c395a755`](https://github.com/foldl/chatllm.cpp/commit/e332c395a75521e2d613ed7e08b9d7a7788e3226) | `attention` | initial implementation of sliding window attention | T4 |
| 2024-01-10 | [`de02b5a6bca3`](https://github.com/foldl/chatllm.cpp/commit/de02b5a6bca304feb0aa29969a416c3a5ff01d1c) | `cpu-overhead` | multiple processing of ntk-mixed. | T15 |
| 2023-12-05 | [`a0073be8ab69`](https://github.com/foldl/chatllm.cpp/commit/a0073be8ab692bf748f7655ab7cfd453c9c19abb) | `kv-cache` | start over strategy and clean up. | T16 |
| 2023-12-05 | [`28c26543fe5b`](https://github.com/foldl/chatllm.cpp/commit/28c26543fe5bf9a26f4cdaf9cad7d9b467e5cc15) | `kv-cache` | add new extending method: `shift`. | T16 |
| 2023-12-04 | [`b769e17fe1b8`](https://github.com/foldl/chatllm.cpp/commit/b769e17fe1b8a432a6973e0e6051b49d5812d492) | `kernels` | sync with ggml rev a399be0977 | — |
