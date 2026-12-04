# Betelgeuse: optymalizacje inference w historii commitów

| | |
| --- | --- |
| Repozytorium | [Betelgeuse-AI/Betelgeuse](https://github.com/Betelgeuse-AI/Betelgeuse) |
| Kategoria w katalogu | Lokalne inference na CPU i GPU |
| Przeanalizowany HEAD | [`163208c240f3`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/163208c240f3bb5330eb1fcd66c896f2423b0169) z 2026-12-03 |
| Historia | 2023-03-10 – 2026-12-03: 12 598 commitów w historii głównej (first-parent); 241 z nich to własne commity Betelgeuse od 2026-11-14, reszta to odziedziczona historia llama.cpp do [`b1b770d90d94`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b1b770d90d94cad9e9ea5b993bdbc383a522fb28) (wersja 1.0.0) |
| Przegląd | 137 przejrzanych po opisie, 104 pominiętych automatycznie (tylko docs, CI, testy), 97 związanych z wydajnością, 97 przeczytanych w całości (plus 9 commitów scalonej gałęzi i 78 commitów docs z pomiarami) |
| Data analizy | 2026-12-04 |

## Najważniejsze wnioski

- Betelgeuse to fork llama.cpp z 241 własnymi commitami z trzech tygodni (2026-11-14 – 2026-12-03). Ma dwa silniki. Pierwszy to wycofany już silnik GGUF, który stronicuje experty dużego MoE z dysku NVMe. Drugi to wydawany natywny silnik Inkling 2 Mini, zaimportowany z projektu Strata i rozwijany dalej. Raport obejmuje tylko własne commity; historię llama.cpp opisze osobna analiza z tej samej kolejki.
- W silniku Inkling prawie cały zysk pochodzi z rezydencji wag, a nie z arytmetyki. Rdzeń pętli rekurencyjnej siedzi w VRAM ([T1. Rdzeń pętli rekurencyjnej przypięty w VRAM i plan rezydencji expertów](#t1-rdzeń-pętli-rekurencyjnej-przypięty-w-vram-i-plan-rezydencji-expertów)), brakujące experty są kopiowane z przypiętej areny przez PCIe ([T2. GPU fetch expertów z przypiętej areny w pamięci hosta](#t2-gpu-fetch-expertów-z-przypiętej-areny-w-pamięci-hosta)), a cache stosuje decayed-LFU ([T4. Decayed-LFU eviction i podział pul NVFP4 i MXFP8](#t4-decayed-lfu-eviction-i-podział-pul-nvfp4-i-mxfp8)). Wyuczony CPU oracle prefetchuje experty w oknach, gdy PCIe stoi ([T3. Wyuczony CPU routing oracle do prefetchu expertów](#t3-wyuczony-cpu-routing-oracle-do-prefetchu-expertów)): w release v0.8.0 mediana wynosi 48,42 tok/s z oracle i 43,99 tok/s bez niego, przy identycznym wyjściu.
- Kernele decode doszły według CUPTI do 93–101% przepustowości DRAM karty RTX 3060 ([T6. Kernele GEMV decode bez shared memory, dopasowane do 28 SM](#t6-kernele-gemv-decode-bez-shared-memory-dopasowane-do-28-sm)). Pozostałe ograniczenie to PCIe ok. 23 GB/s przy jednokanałowej pamięci DDR4.
- Spekulacja przegrywa ze zwykłym decode, gdy wagi są stronicowane ([T14. DSpark z dokładną weryfikacją wsadową i drafterem low-bit](#t14-dspark-z-dokładną-weryfikacją-wsadową-i-drafterem-low-bit)). Zimne experty w rundzie weryfikacji to w 68–88% pojedyncze użycia, więc wspólny fetch prawie nic nie daje. Zysk dał dopiero drafter low-bit, który oddał ok. 610–650 MiB VRAM puli expertów.
- W silniku NVMe ten sam model działał na llama.cpp z `-cmoe` z prędkością 0,128 tok/s, a w Betelgeuse 12,9–13,7 tok/s. Złożyły się na to: wykrywanie missów na GPU z doorbellem ([T17. Stronicowanie expertów GGUF z NVMe przez doorbell na GPU](#t17-stronicowanie-expertów-gguf-z-nvme-przez-doorbell-na-gpu)), pakowanie expertów i O_DIRECT ([T18. Ścieżka odczytu NVMe: pack 4 KiB, O_DIRECT i sortowanie po offsecie](#t18-ścieżka-odczytu-nvme-pack-4-kib-o_direct-i-sortowanie-po-offsecie)), victim cache w RAM ([T19. Victim cache expertów w RAM: wyłączny DtoH i podział Fate](#t19-victim-cache-expertów-w-ram-wyłączny-dtoh-i-podział-fate)) i rezygnacja z prefaultu mapowania ([T21. Kontrola page cache w cgroup: bez prefaultu i zrzut mapowań](#t21-kontrola-page-cache-w-cgroup-bez-prefaultu-i-zrzut-mapowań)). Predyktory routingu ([T20. Predykcja routingu do prefetchu z NVMe: PREKICK i conveyor](#t20-predykcja-routingu-do-prefetchu-z-nvme-prekick-i-conveyor)) nie przyspieszyły niczego na żywo.
- Historia ma dużą wartość dydaktyczną, bo projekt zapisuje każdą misję, także nieudaną, i sam unieważnia swoje wyniki. Rekord 48,3 tok/s silnika Strata okazał się artefaktem zerowej areny, a prompt testowy 16K okazał się niespójnym ciągiem słów.
- Dla unpolar pasuje częściowo jedna technika: kwantyzowany KV cache ([T13. Kwantyzowany KV cache i8r i K8V4 z rotacją Hadamarda](#t13-kwantyzowany-kv-cache-i8r-i-k8v4-z-rotacją-hadamarda)). Reszta dotyczy decode, MoE, GPU NVIDIA albo dysku i nie dotyka prefillu gęstego modelu na CPU ARM.

## Architektura w skrócie

Betelgeuse powstał 2026-11-14 przez przeniesienie silnika „fluxaeros” na llama.cpp v1.0.0 ([`119f7a015e02`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/119f7a015e0256afd40e8d77762768806e710895)). Kod jest w C++ i CUDA, a docelowy sprzęt to konsumencka karta NVIDIA: wszystkie pomiary pochodzą z RTX 3060 12 GB (28 SM, 360 GB/s), Intel i5-12400, 16 GB jednokanałowej DDR4 i dysku NVMe PCIe 3.0. Źródła podają pomiary dwóch silników.

**Silnik GGUF ze stronicowaniem expertów** (`src/moe_*`, wycofany w v0.9.0). Model to Qwen3.8-Flash-Next w kwantyzacji UD-IQ2_XS (architektura `qwen4exp`: 48 warstw, 512 expertów na warstwę, top-10, hybryda z Gated DeltaNet). Wagi zajmują shard 47 GB, a shard z tablicą PLE (per-layer embeddings) 28,8 GB. Wszystko działa w cgroup 14 GB. Dense trunk, uwaga i KV są w VRAM, a experty w puli slotów per warstwa. Miss wykrywa kernel na GPU, który zapisuje plan do zmapowanej pamięci hosta, czyli „doorbell”. Wątek CPU czyta brakujące experty z NVMe przez `io_uring`. Hot path decode to oczekiwanie na odczyt z dysku przy płytkiej kolejce.

**Natywny silnik Inkling 2 Mini** (`tools/inkling2/`, od [`970dae908bb2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/970dae908bb2f2e63f0ae010cb44ed132c7749db)). Czyta oryginalny checkpoint safetensors bez konwersji do GGUF: dense w BF16, experty w NVFP4 (warstwy 0–19) i MXFP8 (20–23). Model ma 24 warstwy fizyczne. Warstwy 6–17 tworzą rdzeń wykonywany trzy razy, więc token to 48 wywołań warstw. Każda warstwa ma 128 expertów, z których router wybiera 8. Experty zajmują ok. 14,6 GiB, czyli więcej niż VRAM. Kod silnika pochodzi ze Strata PR #6520 (licencja MIT, `LICENSE.Strata`). Większość kerneli to kod Strata, a własnym wkładem Betelgeuse są fused GQA, polityka rezydencji, oracle, spekulacja i MLA. Hot path decode to strumień wag przez DRAM GPU, ok. 5,5 GB na token, plus kopie brakujących expertów przez PCIe. Prefill liczy GEMM na tensor cores i strumieniuje experty partiami. Serwer `bel-server` uruchamia ten silnik w procesie i wymusza dostrojone zmienne środowiskowe.

Release v0.9.0 (2026-11-30) przypina profil buildu z CUDA FlashAttention, CUDA graphs i `GGML_NATIVE` ([`a14a771b7ae7`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/a14a771b7ae7c6e0de1c0369c8e919f8a73ca19f)). Według notatki do kerneli te flagi dotyczą backendu ggml, a nie natywnych kerneli Inkling. Jedyny pomiar to jedno sprawdzenie: 49,11 tok/s w v0.9.0 wobec 48,42 tok/s w v0.8.0 na tym samym prompcie.

## Przydatność dla unpolar

| Technika | Ocena | Dlaczego |
| --- | --- | --- |
| [T1. Rdzeń pętli rekurencyjnej przypięty w VRAM i plan rezydencji expertów](#t1-rdzeń-pętli-rekurencyjnej-przypięty-w-vram-i-plan-rezydencji-expertów) | brak | unpolar ma gęsty model 0,8B bez expertów i bez VRAM na iOS |
| [T2. GPU fetch expertów z przypiętej areny w pamięci hosta](#t2-gpu-fetch-expertów-z-przypiętej-areny-w-pamięci-hosta) | brak | iOS nie ma GPU, a Mac ma pamięć zunifikowaną, więc nie ma kopii przez PCIe |
| [T3. Wyuczony CPU routing oracle do prefetchu expertów](#t3-wyuczony-cpu-routing-oracle-do-prefetchu-expertów) | brak | prefetch expertów MoE; unpolar nie ma expertów |
| [T4. Decayed-LFU eviction i podział pul NVFP4 i MXFP8](#t4-decayed-lfu-eviction-i-podział-pul-nvfp4-i-mxfp8) | brak | cache wag na GPU; unpolar mapuje cały model |
| [T5. Fetch expertów nakładany na GEMV trafień](#t5-fetch-expertów-nakładany-na-gemv-trafień) | brak | nakładanie transferu host→GPU, którego unpolar nie ma |
| [T6. Kernele GEMV decode bez shared memory, dopasowane do 28 SM](#t6-kernele-gemv-decode-bez-shared-memory-dopasowane-do-28-sm) | brak | kernele CUDA dla decode; unpolar liczy tylko prefill na CPU (iOS) lub Metal (Mac) |
| [T7. Cały token w jednym CUDA graph z argmaxem na GPU](#t7-cały-token-w-jednym-cuda-graph-z-argmaxem-na-gpu) | brak | unpolar nie generuje tokenów, więc nie ma pętli decode ani argmax |
| [T8. Fused GQA decode attention](#t8-fused-gqa-decode-attention) | brak | kernel uwagi tylko dla decode na CUDA |
| [T9. Elastyczny budżet VRAM między prefill, KV i pulą expertów](#t9-elastyczny-budżet-vram-między-prefill-kv-i-pulą-expertów) | brak | dzieli VRAM między fazy prefill i decode; unpolar ma tylko prefill |
| [T10. Strumieniowanie nierezydentnych expertów w prefill](#t10-strumieniowanie-nierezydentnych-expertów-w-prefill) | brak | strumieniowanie expertów do GPU w prefill |
| [T11. Dekwantyzacja NVFP4 i MXFP8 w kafelku i prefill MoE na tensor cores](#t11-dekwantyzacja-nvfp4-i-mxfp8-w-kafelku-i-prefill-moe-na-tensor-cores) | brak | formaty NVFP4/MXFP8 na tensor cores; unpolar używa wyłącznie Q8_0 |
| [T12. Experty na CPU z aktywacjami INT8 przez doorbell](#t12-experty-na-cpu-z-aktywacjami-int8-przez-doorbell) | brak | ścieżka x86 AVX-VNNI dla expertów; ggml na ARM już liczy Q8_0 z aktywacjami INT8 |
| [T13. Kwantyzowany KV cache i8r i K8V4 z rotacją Hadamarda](#t13-kwantyzowany-kv-cache-i8r-i-k8v4-z-rotacją-hadamarda) | częściowa | KV ma 12,6 MB w 6 warstwach uwagi; K8/V4 dałby kilka MB marginesu pod limitem 130 MB, jeśli dryf odczytów zmieści się w budżecie 0,01 |
| [T14. DSpark z dokładną weryfikacją wsadową i drafterem low-bit](#t14-dspark-z-dokładną-weryfikacją-wsadową-i-drafterem-low-bit) | brak | spekulacja; unpolar niczego nie generuje |
| [T15. ngram-mod bez modelu draftującego](#t15-ngram-mod-bez-modelu-draftującego) | brak | spekulacja; unpolar niczego nie generuje |
| [T16. MLA V2 i rzadka uwaga CISA na latentnym KV](#t16-mla-v2-i-rzadka-uwaga-cisa-na-latentnym-kv) | brak | kompresja KV dla kontekstu 128K+ przez projekcję wyuczoną na modelu; unpolar ma n_ctx do 2 048 i nie może zmieniać modelu |
| [T17. Stronicowanie expertów GGUF z NVMe przez doorbell na GPU](#t17-stronicowanie-expertów-gguf-z-nvme-przez-doorbell-na-gpu) | brak | stronicowanie expertów z dysku; model unpolar mieści się w mapowaniu |
| [T18. Ścieżka odczytu NVMe: pack 4 KiB, O_DIRECT i sortowanie po offsecie](#t18-ścieżka-odczytu-nvme-pack-4-kib-o_direct-i-sortowanie-po-offsecie) | brak | odczyty NVMe dla wag większych niż RAM |
| [T19. Victim cache expertów w RAM: wyłączny DtoH i podział Fate](#t19-victim-cache-expertów-w-ram-wyłączny-dtoh-i-podział-fate) | brak | cache expertów w RAM; brak expertów |
| [T20. Predykcja routingu do prefetchu z NVMe: PREKICK i conveyor](#t20-predykcja-routingu-do-prefetchu-z-nvme-prekick-i-conveyor) | brak | predykcja routingu MoE |
| [T21. Kontrola page cache w cgroup: bez prefaultu i zrzut mapowań](#t21-kontrola-page-cache-w-cgroup-bez-prefaultu-i-zrzut-mapowań) | brak | dotyczy MAP_POPULATE i cgroup na Linuksie; na iOS czyste strony mapowanego pliku nie wchodzą do footprintu (mapowane wagi to 1,0 MB w budżecie) |

## Oś czasu optymalizacji

- **2026-11-14 – 11-15: port i ścieżka I/O silnika GGUF.** Port fluxaeros na v1.0.0 ([`119f7a015e02`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/119f7a015e0256afd40e8d77762768806e710895)), pager dla GGUF w wielu shardach ([`0703ea4be294`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/0703ea4be2947b9926c77f15858591542865cef8)) i pack v4 z krokiem 4 KiB ([`88b51b866ab7`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/88b51b866ab7a29d43d74873d585b8f982fa11fc)). Potem odczyty sortowane po offsecie ([`1b35bd1877fc`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/1b35bd1877fc1c76ff21353d769c3360af23b6fa)) i usunięcie prefaultu, które prawie podwoiło prefill ([`a1f484ca5fef`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/a1f484ca5fef3422d75392da31591f4e27765f89)). W tym samym czasie trwała seria prób wyłączenia busy-poll w pętli zbierania wyników, zakończona revertami ([`3db5c05a3b72`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/3db5c05a3b722de43bdfb5700892af32fa360a10), [`1609089eda4e`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/1609089eda4e6683543ce3bc423fca7477021ae4)).
- **2026-11-16 – 11-17: misje 30–69, czyli cache i predyktory.** Weszły O_DIRECT dla odczytów na żądanie ([`13b69fdde293`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/13b69fdde293a1e89dc9890098241dfba111da2e)), nieblokujący victim cache ([`2f5207e32ce4`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/2f5207e32ce48e5cea737fb9387d70910fe072cb)) i Fate ([`91ca6aabb5c2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/91ca6aabb5c24b4bcfaf39b84cd2976c7959e45f)). Próbowano też PREKICK, lookahead i wyuczonego conveyora ([`890a4ca58d42`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/890a4ca58d42e6bc3c29470f1f2fe21801c7b57f)), który okazał się 2,4 razy wolniejszy.
- **2026-11-20 – 11-21: misje 79–89.** TinyLFU i jego wycofanie ([`76ee24da94e7`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/76ee24da94e774bfe77abfffd02891353cdf8abf), [`ca6fbbf30545`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/ca6fbbf305455379488b9a9fdbfc3e6963a88f02)), strumieniowanie expertów w prefill bez zaliczonego testu jakości ([`6ee9bf28f60d`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/6ee9bf28f60d90b5df5fc28caf86809d6a9a8584)) oraz zwolnienie stron przed areną ([`8a997317c7e1`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/8a997317c7e1bdec3baf1a82b74b2c941ae0ac12)). Po tym okresie silnik GGUF przestał się rozwijać.
- **2026-11-24: import silnika Inkling ze Strata** ([`970dae908bb2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/970dae908bb2f2e63f0ae010cb44ed132c7749db)) z fused GQA i rdzeniem w VRAM. Serwer dostał K8/V4 ([`e1538e9954a1`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e1538e9954a191d352cae0697b5908b0e477c913)).
- **2026-11-25: rezydencja zależna od fazy.** Dwie wersje GPU fetch ([`e87c41b13c9c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e87c41b13c9c0abe8bf0f47b6746f56158417a0a), [`f88156d77d15`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/f88156d77d15752996c8ae2592ab36206a2fc728)), dochodzenie Strata kontra Bel i odbudowa grafu po zmniejszeniu KV ([`b42be84b909c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b42be84b909c3b8d9f354aad52a4c2d453a816aa)).
- **2026-11-26: CUPTI i kernele.** Decayed-LFU, nakładanie fetchu, geometria GEMV i argmax na GPU ([`39c6ca980372`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/39c6ca9803727fc57f0dde70f85dddef1bb85bc3)). Potem GEMV bez shared memory ([`5218f01ae59e`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/5218f01ae59e8f1de177c51f31ed46285e97d581)), balans pul ([`b23825de7f7c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b23825de7f7c0f081d07d6410617ea99fba28904)), kernele u2 i przejście faz ([`e16a2a7f2785`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e16a2a7f27851bcd0e6b27af3f490fd73b1e60e5), [`eba5fd4bf826`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/eba5fd4bf826389ee7df4f2c12f4d2cee705fa5a)) oraz release v0.7.0 ([`dc2c2bc839d5`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/dc2c2bc839d53f1df761e48bec4eb11ef1b48649)).
- **2026-11-27 – 11-28: oracle i spekulacja.** Trening i integracja CPU oracle ([`d5c02f87131b`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/d5c02f87131bb071d418ea1db552210f1806e55f), [`b657718360c9`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b657718360c936fd99b4c443547dbd123d5286da)). Na gałęzi powstały natywny DSpark, weryfikacja wsadowa, drafter low-bit i audyt sufitu sprzętowego ([`e5e3a3fc68cd`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e5e3a3fc68cdf68922333bb270871339995733e4) – [`8aa226f46abb`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/8aa226f46abbb08de215ccbda8fd1b8ef7e9dfd4)).
- **2026-11-29 – 11-30: v0.8.0 i v0.9.0.** Wyszedł release z instalatorem ([`a6bc8a4ad41d`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/a6bc8a4ad41d555103a070894155cc52c943c965)). Następnie MLA V2 i CISA ([`d1d9f22cd9b5`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/d1d9f22cd9b521c6018d21d9b2641dffb2c0bcc8)), scalone do main ([`ea3d467db9ff`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/ea3d467db9ffdaa693e15a1694a7e9b5f01a2658)), oraz ngram-mod ([`52f285cf02f5`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/52f285cf02f5d5bcbe885a09a5137c567fdda5ed)).
- **2026-12-01 – 12-03: tylko inżynieria wydania.** Powstały pakiety Windows CUDA bez natywnego silnika Inkling. Brak zmian wydajności.

## Techniki

### T1. Rdzeń pętli rekurencyjnej przypięty w VRAM i plan rezydencji expertów

![T1: Rdzeń pętli rekurencyjnej przypięty w VRAM i plan rezydencji expertów](betelgeuse-ai--betelgeuse/t1.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`970dae908bb2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/970dae908bb2f2e63f0ae010cb44ed132c7749db) wprowadzenie (kolejność „najpierw rdzeń”, pule zwalniane od ogona, profil tras), [`e1538e9954a1`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e1538e9954a191d352cae0697b5908b0e477c913) serwer ignoruje stary profil tras ze środowiska, [`f88156d77d15`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/f88156d77d15752996c8ae2592ab36206a2fc728) rdzeń wyłączony z wyboru ofiary, [`b23825de7f7c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b23825de7f7c0f081d07d6410617ea99fba28904) zabezpieczenie puli mniejszej niż rdzeń |
| PR | Brak (commity bezpośrednio na main) |
| unpolar | **brak**: unpolar uruchamia gęsty model 0,8B bez expertów, a na iOS nie ma VRAM |

**Problem.** Experty Inkling 2 Mini zajmują ok. 14,6 GiB, a karta ma 12 GB. Ledger z [`b42be84b909c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b42be84b909c3b8d9f354aad52a4c2d453a816aa) podaje, że referencyjny `ink2ref` „needs all 24 layers resident in VRAM, about 14.6 GiB” i kończy się błędem OOM. Trzeba więc zdecydować, które experty trzymać w VRAM. Warstwy nie są równe: warstwy 6–17 tworzą rdzeń wykonywany trzy razy na token, więc każdy ich expert może być potrzebny do trzech razy w jednym tokenie.

**Mechanizm.** `expert_placement_order()` najpierw podaje wszystkie 1 536 expertów warstw 6–17, a potem experty zewnętrzne (warstwy 0–5 i 18–23) posortowane według profilu tras. Profil to plik `.freq` z licznikami wyborów z nagranego decode. `setup_offload()` wypełnia sloty w tej kolejności, więc rdzeń zajmuje sloty NVFP4 0–1535. Pule kurczą się tylko od ogona, a `pools_release()` zwalnia najpierw sloty MXFP8, potem ogon NVFP4. Wzrost KV i workspace prefill zabierają więc experty zewnętrzne, a nie rdzeń. Gdy GPU zaczął wymieniać experty w decode ([T2. GPU fetch expertów z przypiętej areny w pamięci hosta](#t2-gpu-fetch-expertów-z-przypiętej-areny-w-pamięci-hosta)), [`f88156d77d15`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/f88156d77d15752996c8ae2592ab36206a2fc728) dodał w `k_cache_plan` i `k_promote_plan` warunek, który pomija właścicieli slotów z warstw 6–17. [`b23825de7f7c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b23825de7f7c0f081d07d6410617ea99fba28904) wyłącza GPU fetch dla NVFP4, gdy pula ma mniej niż `LOOP_NV_SLOTS + FETCH_MAX` (1 600) slotów. Bez tego przy 128K kontekstu indeks slotu wychodził poza zakres. `bel-server` sam wybiera profil tras leżący obok checkpointu: `inkling2-routes-best512.freq` dla kontekstu od 16 385 do 20 480 tokenów (domyślnie 16 896), a w pozostałych przypadkach `inkling2-routes-256k-decode.freq`.

**Efekt.** Ledger z [`f88156d77d15`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/f88156d77d15752996c8ae2592ab36206a2fc728) (prompt Python 83 tokeny + 2048, jeden wątek CPU): „Bel packed GPU fetch, first attempt | 7.0 tok/s | 20.1 tok/s” wobec „Bel packed GPU fetch, loop-core protected | 7.4 tok/s | 36.3 tok/s”. Plik HANDOFF z [`970dae908bb2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/970dae908bb2f2e63f0ae010cb44ed132c7749db): „A route-aware placement run improved the short-context baseline from 25.9 to 32.2 tok/s at 128 generated tokens”. RESULTS z [`b5365cc34f97`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b5365cc34f974f567fec7f0e6a0d0afe27757290): „Every captured trace had zero CPU misses in layers 6-17.” Interpretacja: rdzeń daje 36 z 48 wywołań warstw na token, więc trzymanie go w całości w VRAM usuwa ok. trzech czwartych możliwych missów.

**Koszty i ograniczenia.** Rdzeń zajmuje „the `6.88 GB` pinned loop core” ([`b23825de7f7c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b23825de7f7c0f081d07d6410617ea99fba28904)), czyli ponad połowę karty. Sztywną podłogę 1 536 slotów zmierzono i odrzucono jeszcze przed commitem. TASK.md z [`970dae908bb2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/970dae908bb2f2e63f0ae010cb44ed132c7749db): „it changed warm decode by only +0.18 tok/s while reducing warm prefill by 41%”. Statyczny profil tras łatwo się przeucza: „A profile recorded from that exact decode overfit and fell to 29.4 tok/s” (RESULTS w [`970dae908bb2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/970dae908bb2f2e63f0ae010cb44ed132c7749db)). Część wyników z profilem zmierzono na archiwalnym prompcie 16K, który [`f88156d77d15`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/f88156d77d15752996c8ae2592ab36206a2fc728) uznał później za niespójny (zob. „Ślepe zaułki i regresje”).

**Jak przenieść do innych silników.** Plan rezydencji ma liczyć użycia wag na token, a nie warstwy. Dotyczy to modeli z rekurencją po głębokości (looped transformers, Universal Transformer), shared expertów i warstw współdzielonych. Potrzebne kroki to: kolejność umieszczania „najpierw wagi używane wielokrotnie”, zwalnianie pul tylko od ogona i wyłączenie przypiętego zbioru z wyboru ofiary. W llama.cpp podobny efekt dają ręczne reguły `--override-tensor`, ale bez automatycznego profilu tras.

**Przydatność dla unpolar.** Brak. `basal-omni-pico` jest gęsty: nie ma expertów, a jego 18 warstw Gated DeltaNet to rekurencja po tokenach, nie po głębokości. Na iOS nie ma też VRAM, którą trzeba by dzielić.

### T2. GPU fetch expertów z przypiętej areny w pamięci hosta

![T2: GPU fetch expertów z przypiętej areny w pamięci hosta](betelgeuse-ai--betelgeuse/t2.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`e87c41b13c9c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e87c41b13c9c0abe8bf0f47b6746f56158417a0a) wprowadzenie (rejestracja aliasów mmap całymi warstwami), [`e81be4c45d6b`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e81be4c45d6b047a638fd432e2d6dba603387f6d) rejestracja per expert, MXFP8, maska kwalifikacji, [`f88156d77d15`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/f88156d77d15752996c8ae2592ab36206a2fc728) zastąpienie jedną przypiętą areną w stylu Strata, [`39c6ca980372`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/39c6ca9803727fc57f0dde70f85dddef1bb85bc3) poprawka promocji z pustym źródłem, wyłączenie ringu CPU na tych warstwach, [`eba5fd4bf826`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/eba5fd4bf826389ee7df4f2c12f4d2cee705fa5a) domyślnie w serwerze, arena trzymana między requestami, [`dc2c2bc839d5`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/dc2c2bc839d53f1df761e48bec4eb11ef1b48649) pomiary release |
| PR | Brak |
| unpolar | **brak**: na iOS nie ma GPU, a Mac ma pamięć zunifikowaną bez kopii przez PCIe |

**Problem.** Bez GPU fetch nierezydentne experty liczy CPU ([T12. Experty na CPU z aktywacjami INT8 przez doorbell](#t12-experty-na-cpu-z-aktywacjami-int8-przez-doorbell)). RESULTS z [`b5365cc34f97`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b5365cc34f974f567fec7f0e6a0d0afe27757290): „total CPU expert misses per generated token ... were 44.21 at 1K, 42.69 at 4K, 45.71 at 8K, and 45.03 at 16K”. Przy ok. 44 missach na token decode zatrzymywał się na 26–30 tok/s.

**Mechanizm.** Na granicy prefill i decode silnik alokuje jedną arenę `cudaHostAlloc(Mapped|Portable)`. Trafia do niej każdy expert spoza warstw 6–17, czyli NVFP4 z warstw 0–5 i 18–19 oraz wszystkie MXFP8 z warstw 20–23. Każdy jest spakowany w układzie slotu i wyrównany do 256 B. Wskaźniki urządzenia trafiają do `E.xsrc_d`, a maska `fetch_ok` oznacza experty kwalifikujące się do kopii. W decode `k_cache_plan` wybiera ofiarę, przepisuje tablice wskaźników i wypełnia listę kopii. Kernel `k_fetch` kopiuje cały expert, czytając zmapowaną pamięć hosta przez SM. Liczba kopii leży w pamięci GPU, więc całość mieści się w przechwyconym grafie ([T7. Cały token w jednym CUDA graph z argmaxem na GPU](#t7-cały-token-w-jednym-cuda-graph-z-argmaxem-na-gpu)). Widoki `expert_parts` zostają przepięte do areny, więc ścieżka CPU i strumieniowanie w prefill też czytają przypiętą pamięć zamiast page cache. Od [`eba5fd4bf826`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/eba5fd4bf826389ee7df4f2c12f4d2cee705fa5a) arena przeżywa kolejne requesty (`INK2_RELEASE_ARENA_PREFILL=1` przywraca zwalnianie) i wypełnia ją kilka wątków CPU naraz. Pierwsza wersja ([`e87c41b13c9c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e87c41b13c9c0abe8bf0f47b6746f56158417a0a), [`e81be4c45d6b`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e81be4c45d6b047a638fd432e2d6dba603387f6d)) nie kopiowała wag. Rejestrowała `cudaHostRegister` na aliasie mmap wybranych expertów, ale rejestracja trwała do 1,6 s w przejściu faz, a większość missów i tak szła na CPU.

**Efekt.** Ledger z [`a37ca63f2f7f`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/a37ca63f2f7fa41c240b9a369cd6b1a0bf3fce50) (pierwsza wersja, budżet 640 MiB): „Python-cache prompt, 83 tokens | 2048 | ~26.5 tok/s | **33.4 tok/s**”. Ledger z [`39c6ca980372`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/39c6ca9803727fc57f0dde70f85dddef1bb85bc3): „H2D transfer cost: `~23.0 GB/s` via `k_fetch` (`195 us` per 4.48 MB NVFP4 expert, `356 us` per 8.21 MB MXFP8 expert)”. RESULTS release v0.7.0 z [`dc2c2bc839d5`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/dc2c2bc839d53f1df761e48bec4eb11ef1b48649): „GPU-fetch arena prepared after prefill: 8383 MiB pinned for evictable outer experts”, „Phase transition 12.82 s (one-time arena preparation), decode 41.44 tok/s”, a przy kolejnym requeście „29.8 ms phase transition and 46.88 tok/s decode”.

**Koszty i ograniczenia.** Arena przypina ok. 8,2 GiB z 16 GB RAM, a jej pierwsze przygotowanie trwa 11–13 s. Strata przypinała arenę przed prefill, co zabierało page cache plikowi mmap. RUN-DIFFERENCE z [`c4ad0e1387d5`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/c4ad0e1387d59c2c259b25c395c0884143ea7e1c): „prefill fell from about 781 to 259 pp/s because the pinned arena reduces the page cache available to the mmap'd source”. Rejestracja wielu warstw w pierwszej wersji kończyła się nielegalnym dostępem do pamięci przy odtwarzaniu grafu. Ledger z [`e81be4c45d6b`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e81be4c45d6b047a638fd432e2d6dba603387f6d): „Layers whose experts were not registered produced null source pointers, and `k_fetch_parts` dereferenced them during graph replay”.

**Jak przenieść do innych silników.** Dotyczy silników z offloadem MoE przez PCIe (llama.cpp z `--cpu-moe` lub `-ot`, ktransformers). Kopia całego expertu do slotu GPU opłaca się, gdy rozmiar expertu podzielony przez przepustowość PCIe jest mniejszy niż czas policzenia go na CPU. Na tej maszynie 195 µs przy 4,48 MB. Warunki: budżet przypiętej pamięci hosta, plan cache po stronie GPU, jeśli silnik używa CUDA graphs, oraz arena przypinana dopiero po prefill, żeby nie zabierać page cache.

**Przydatność dla unpolar.** Brak. Na iOS inference działa na CPU bez GPU. Na Macu Metal korzysta z pamięci zunifikowanej, a cały model mieści się w budżecie 730 MB, więc nie ma czego kopiować przez PCIe.

### T3. Wyuczony CPU routing oracle do prefetchu expertów

![T3: Wyuczony CPU routing oracle do prefetchu expertów](betelgeuse-ai--betelgeuse/t3.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`21816832b3f3`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/21816832b3f3460074deb90502a2445368497fc2) studium wykonalności i zrzut śladów, [`dbf0c069f1f9`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/dbf0c069f1f91012b9a60a54c16f387389b3750e) porównanie CPU INT8, GPU i wariantu hybrydowego, [`d5c02f87131b`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/d5c02f87131bb071d418ea1db552210f1806e55f) trening na 250K tokenów, [`b657718360c9`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b657718360c936fd99b4c443547dbd123d5286da) integracja w silniku, [`a6bc8a4ad41d`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/a6bc8a4ad41d555103a070894155cc52c943c965) pomiar release v0.8.0, [`8944c5909049`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/8944c59090490e3b3b8175de6e0fee481a5dd5c8) wariant dla weryfikacji wsadowej |
| PR | Brak |
| unpolar | **brak**: przewiduje experty MoE do prefetchu, a unpolar nie ma expertów |

**Problem.** Po wprowadzeniu [T1. Rdzeń pętli rekurencyjnej przypięty w VRAM i plan rezydencji expertów](#t1-rdzeń-pętli-rekurencyjnej-przypięty-w-vram-i-plan-rezydencji-expertów)–[T6. Kernele GEMV decode bez shared memory, dopasowane do 28 SM](#t6-kernele-gemv-decode-bez-shared-memory-dopasowane-do-28-sm) odsłonięty fetch nadal kosztował ok. 5 ms na token. README z [`21816832b3f3`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/21816832b3f3460074deb90502a2445368497fc2): „Prelude `L0..5` accounts for 84% of NVFP4 misses and 52% of all H2D bytes”, przy ruchu „`106.6 MB/tok`”.

**Mechanizm.** Token ma dwa okna, w których PCIe stoi: trzy przebiegi rdzenia (rdzeń jest w VRAM, [T1. Rdzeń pętli rekurencyjnej przypięty w VRAM i plan rezydencji expertów](#t1-rdzeń-pętli-rekurencyjnej-przypięty-w-vram-i-plan-rezydencji-expertów)) i GEMV unembed na 200 058 wierszach. Oracle przewiduje experty, zanim router do nich dojdzie, i kopiuje je w tych oknach. Kernele „tap” na GPU zapisują stany ukryte FP16 do pamięci `cudaHostAllocMapped`: tap0 po prelude, tap1 w rdzeniu i tap6 przed unembed. Razem z nimi zapisują historię tras i bitmapy rezydencji, a potem robią `__threadfence_system()` i zwiększają licznik sekwencji. Wątek koordynujący na CPU czeka na licznik w pętli `_mm_pause`. Następnie liczy sieć I2O2: kwantyzację do u8, GEMV przez `_mm256_dpbusd_epi32` (AVX-VNNI), bloki RMSNorm z rezydualnym połączeniem, modulację per warstwa, głowice i sigmoid. Pracę dzieli na wątki przypięte do osobnych rdzeni fizycznych. Plan prefetchu obejmuje nierezydentne experty z prawdopodobieństwem co najmniej `tau` (domyślnie 0,22), do 8 na warstwę, w ramach budżetu bajtów. Każdy przewidziany expert dostaje też bonus przy wyborze ofiary (2,0 × p). Kernel `k_oracle_plan` przyjmuje plan tylko wtedy, gdy numer sekwencji się zgadza; w przeciwnym razie liczy spóźnienie i nic nie pobiera. `k_fetch_oracle` działa na strumieniu o **niskim** priorytecie. Unembed jest podzielony: pierwszy kawałek ma 8 192 wiersze, dopiero potem rusza plan, więc CPU zdąży. Oracle nie zmienia routingu, tylko rezydencję, więc wyjście jest bit-identyczne.

**Efekt.** RESULTS release v0.8.0 z [`a6bc8a4ad41d`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/a6bc8a4ad41d555103a070894155cc52c943c965) (spakowane binarki, `-c 16896 -t 5`, K8/V4, greedy): „Oracle enabled short-workload median: **48.42 tok/s**, peak **49.99 tok/s**” wobec „Oracle disabled short-workload median: 43.99 tok/s”. Dla 16K: „47.05 tok/s | 44.70 tok/s”. Hashe wszystkich sześciu wyjść są identyczne. README z [`b657718360c9`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b657718360c936fd99b4c443547dbd123d5286da): „Baseline (`0`) ... **45.15 tok/s**” wobec „**Combined (`tau=0.22`)** ... **50.31 tok/s (+5.16, -2.27 ms/tok)**”. Terminowość: „Coda hit `506-511/511` (`99.0-100%`) deadlines”. Przypięcie wątków „cut live per-step CPU latency from `~34 ms` (CFS contention on core `0`) down to `51-59 us`”. Strumień o niskim priorytecie był konieczny: „Launching `k_fetch_oracle` on the high-priority demand `E.fetch_stream` ... preempted Loop and `unembed` kernels by `+1.10 ms/tok`”.

**Koszty i ograniczenia.** Oracle potrzebuje AVX-VNNI, pięciu rdzeni CPU i pary plików 8,94 MiB wytrenowanych na tym jednym modelu: 250 823 tokeny decode z 697 promptów według [`d5c02f87131b`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/d5c02f87131bb071d418ea1db552210f1806e55f). Precyzja bajtowa prefetchu to 59–72%, więc część ruchu PCIe idzie na marne. Model mniejszy niż L3 jest kluczowy, co pokazuje [`dbf0c069f1f9`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/dbf0c069f1f91012b9a60a54c16f387389b3750e): „spilling out of the `18 MiB` L3 saturates single-channel DDR4 and halves PCIe transfer bandwidth!”. Dokładniejszy offline wariant tap0+3 przegrał w zamkniętej pętli, bo jego okno było krótsze. Handover w [`a6bc8a4ad41d`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/a6bc8a4ad41d555103a070894155cc52c943c965): „Do not assume offline accuracy gains transfer to decode throughput: the conveyor is bounded by exposed PCIe and by the lead time of each tap.”

**Jak przenieść do innych silników.** Dotyczy każdego silnika MoE ze stronicowaniem expertów, w którym istnieje okno bez transferu dłuższe niż czas predykcji plus kopii. Kroki:
1. Zrzucić ślady: stany ukryte w wybranych punktach i trasy.
2. Wytrenować małą sieć z distillation z routera i stratą ważoną bajtami nierezydentnych expertów.
3. Trzymać model w L3 i liczyć go na CPU obok GPU.
4. Publikować stan przez zmapowaną pamięć i licznik sekwencji, bez `cudaMemcpy`.
5. Prefetchować na strumieniu o niskim priorytecie i odrzucać spóźnione plany.

Sam pomysł zawiódł w silniku NVMe ([T20. Predykcja routingu do prefetchu z NVMe: PREKICK i conveyor](#t20-predykcja-routingu-do-prefetchu-z-nvme-prekick-i-conveyor)), bo tam okno między predykcją a missem było krótkie.

**Przydatność dla unpolar.** Brak. Oracle zmienia tylko to, które experty są w szybkiej pamięci. Model unpolar nie ma expertów, a wszystkie jego wagi są mapowane.

### T4. Decayed-LFU eviction i podział pul NVFP4 i MXFP8

![T4: Decayed-LFU eviction i podział pul NVFP4 i MXFP8](betelgeuse-ai--betelgeuse/t4.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`39c6ca980372`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/39c6ca9803727fc57f0dde70f85dddef1bb85bc3) decayed-LFU w `k_cache_plan`, [`b23825de7f7c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b23825de7f7c0f081d07d6410617ea99fba28904) limit licznika 4,0, decay 0,96, pula MXFP8 liczona z miejsca ponad rdzeń, zabezpieczenie przed pustą ofiarą |
| PR | Brak |
| unpolar | **brak**: to cache wag na GPU, a unpolar mapuje cały model |

**Problem.** Import ([`970dae908bb2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/970dae908bb2f2e63f0ae010cb44ed132c7749db)) wybierał ofiary według LRU. Od [`39c6ca980372`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/39c6ca9803727fc57f0dde70f85dddef1bb85bc3) pula MXFP8 miała stałą frakcję 0,15 całej VRAM, która przy rosnącym KV zjadała pulę NVFP4. Ledger z [`b23825de7f7c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b23825de7f7c0f081d07d6410617ea99fba28904): „`319 -> 202` at 32K, `-> 95` at 64K, `-> <1536` total NV crash at 128K”.

**Mechanizm.** Każda para (warstwa, expert) ma licznik `cnt` typu float. Każde użycie go zwiększa, także w każdym przebiegu pętli rdzenia. Kernel `k_decay` mnoży wszystkie liczniki przez `decay` raz na token. Wynik ofiary to `(min(65535, cnt·256) << 48) | (stamp << 16) | slot`: najmniejszy licznik, a przy remisie najstarszy znacznik LRU. Sloty trafione w bieżącym wywołaniu i sloty rdzenia są wykluczone. [`b23825de7f7c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b23825de7f7c0f081d07d6410617ea99fba28904) ogranicza licznik do 4,0 i obniża decay z 0,97 do 0,96. Pula MXFP8 dostaje 0,48 budżetu ponad rdzeń: `evict = budget − 1536 · NV_BYTES`, `nslot_mx = clamp(0,48 · evict / MX_BYTES, 64, 512)`. `pools_fill` przelicza ją po każdym wzroście KV.

**Efekt.** Ledger z [`39c6ca980372`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/39c6ca9803727fc57f0dde70f85dddef1bb85bc3): mediana pięciu zadań „`36.6 tok/s` to `40.8 tok/s`”. W tym samym commicie są też [T5. Fetch expertów nakładany na GEMV trafień](#t5-fetch-expertów-nakładany-na-gemv-trafień), geometria GEMV i argmax na GPU, więc zysk nie jest izolowany. Ledger z [`b23825de7f7c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b23825de7f7c0f081d07d6410617ea99fba28904) (symulacja śladów 5 zadań po 512 tokenów): „Belady OPT transfers `63.3 MB/tok` mean ... vs `127.7 MB/tok` for un-capped `dLFU(0.97)`”, „~85% of the OPT gap comes from clairvoyance over high-entropy tail picks”. Limit „clears stale phase-hot experts faster than uncapped decay (`~34` vs `~117` tokens)”. Wynik na żywo: „median `41.9 -> 42.2 tok/s` ... mean transfer `124.7 -> 122.8 MB/tok`”. Długi kontekst: 32K „36.2 tok/s” → „37.8 tok/s”, 64K „30.8” → „32.8”, a 128K i8r przestał padać i daje „23.8 tok/s”.

**Koszty i ograniczenia.** Polityka online przesyła dwa razy więcej bajtów niż wyrocznia Belady, a według ledgera większość tej różnicy to losowe wybory z ogona, których żadna polityka przyczynowa nie przewidzi. Parametry dobrano na pięciu zadaniach.

**Jak przenieść do innych silników.** Dotyczy każdego cache expertów: SLRU `llama-moe-cache` w llama.cpp, ktransformers, mistral.rs. Wystarczy decay licznika raz na token i górny limit, żeby szybko zapominać fazę promptu. Do oceny zapasu służy offline replay śladów z wyrocznią Belady. Pule dla formatów o różnych rozmiarach należy liczyć z miejsca, które zostaje po zbiorze przypiętym na stałe.

**Przydatność dla unpolar.** Brak. unpolar nie ma cache wag, bo cały model jest mapowany z pliku.

### T5. Fetch expertów nakładany na GEMV trafień

![T5: Fetch expertów nakładany na GEMV trafień](betelgeuse-ai--betelgeuse/t5.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`39c6ca980372`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/39c6ca9803727fc57f0dde70f85dddef1bb85bc3) wprowadzenie (osobny strumień, 2 CTA na kopię, dwa przebiegi GEMV), [`b23825de7f7c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b23825de7f7c0f081d07d6410617ea99fba28904) najwyższy priorytet strumienia i streaming stores `__stwt`, [`e16a2a7f2785`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e16a2a7f27851bcd0e6b27af3f490fd73b1e60e5) kopia w dwóch częściach (w13, w2) |
| PR | Brak |
| unpolar | **brak**: unpolar nie ma transferu host→GPU do ukrywania |

**Problem.** W warstwie MoE GPU czekał na kopię brakujących expertów, zanim policzył wszystkie osiem. W tym czasie można było liczyć experty już obecne w VRAM.

**Mechanizm.** `k_cache_plan` zapisuje dwie listy, `hit_ids` (rezydentne) i `miss_ids` (w trakcie kopii), a pozostałe pozycje ma ustawione na −1. Kernele GEMV dla wybranych expertów kończą pracę od razu dla `e < 0`, więc ten sam kernel służy do obu przebiegów. Kolejność w warstwie: plan na strumieniu głównym, event, `k_fetch` na `fetch_stream` z dwoma CTA na kopię (było 96), równolegle GEMV trafień na strumieniu głównym, oczekiwanie na event i GEMV missów. Oba strumienie są w przechwyconym grafie. [`b23825de7f7c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b23825de7f7c0f081d07d6410617ea99fba28904) nadaje `fetch_stream` najwyższy priorytet z `cudaDeviceGetStreamPriorityRange` i zapisuje sloty przez `__stwt`, żeby nie wypychać L2. [`e16a2a7f2785`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e16a2a7f27851bcd0e6b27af3f490fd73b1e60e5) dzieli kopię na w13 i w2, więc gate_up missa rusza, gdy dotrze pierwsza część.

**Efekt.** CUPTI w [`5218f01ae59e`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/5218f01ae59e8f1de177c51f31ed46285e97d581): „`6.507 ms` raw `k_fetch` with `1.470 ms` overlapped behind Pass-1 `k_gemv` hits”. Ledger z [`b23825de7f7c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b23825de7f7c0f081d07d6410617ea99fba28904): „`split_fetch` already hides `1.35 ms/tok` (~100% of outer-layer hit GEMVs), leaving `~4.87 ms/tok` exposed inside `moe()`”. Zysk end-to-end jest wliczony w medianę 36,6 → 40,8 tok/s z [`39c6ca980372`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/39c6ca9803727fc57f0dde70f85dddef1bb85bc3) i nie jest izolowany.

**Koszty i ograniczenia.** Nakładanie nie ukryje więcej, niż trwa praca na trafieniach. Ponad 4,8 ms na token zostaje odsłonięte i właśnie to atakuje oracle ([T3. Wyuczony CPU routing oracle do prefetchu expertów](#t3-wyuczony-cpu-routing-oracle-do-prefetchu-expertów)). Każdy kernel selekcji jest uruchamiany dwa razy na warstwę. Kopia ma tylko 2 CTA, żeby nie zabierać SM obliczeniom.

**Jak przenieść do innych silników.** Dotyczy offloadu MoE przez PCIe: plan rezydencji po stronie GPU, osobny strumień kopii z wysokim priorytetem i małą liczbą bloków, a kernel GEMV przyjmujący listę expertów z wartownikiem −1. Ten sam kernel liczy wtedy trafienia i missy bez osobnych wariantów.

**Przydatność dla unpolar.** Brak. Na iOS nie ma GPU, a na Macu wagi są w pamięci zunifikowanej i nie trzeba ich kopiować.

### T6. Kernele GEMV decode bez shared memory, dopasowane do 28 SM

![T6: Kernele GEMV decode bez shared memory, dopasowane do 28 SM](betelgeuse-ai--betelgeuse/t6.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`970dae908bb2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/970dae908bb2f2e63f0ae010cb44ed132c7749db) kernele ze Strata, [`39c6ca980372`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/39c6ca9803727fc57f0dde70f85dddef1bb85bc3) geometria startu według liczby SM, [`5218f01ae59e`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/5218f01ae59e8f1de177c51f31ed46285e97d581) GEMV BF16 bez shared memory, half-warp dla down NVFP4, MXFP8 z SwiGLU liczonym raz, [`e16a2a7f2785`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e16a2a7f27851bcd0e6b27af3f490fd73b1e60e5) kernel `k_gemv_nvfp4_u2`, GEMV dla K = 64, softcap w unembed, [`db1f05d1b5c5`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/db1f05d1b5c5174f38c2739878740a28205f7728) `__launch_bounds__(128, 8)` i dekodowanie przez `__byte_perm` |
| PR | Brak |
| unpolar | **brak**: kernele CUDA dla decode; unpolar liczy tylko prefill na CPU lub w Metal |

**Problem.** Decode jednego tokenu czyta ok. 5,5 GB wag. CUPTI z [`5218f01ae59e`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/5218f01ae59e8f1de177c51f31ed46285e97d581) dla binarki [`39c6ca980372`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/39c6ca9803727fc57f0dde70f85dddef1bb85bc3): „Dense BF16 projections (`proj` + `qkv`): `5.529 ms` (... `80-88 regs`, up to `27.6 KB` smem -> 2-3 CTAs/SM occupancy)”, „`unembed` (`k_gemv_bf16<8>`): `2.605 ms`”, „`moe_nv` (`k_gemv_nvfp4_sel<2>`): `5.677 ms`”, „`moe_mx` ... `1.026 ms` (... redundant per-CTA `swiglu1`)”. Dolna granica wynosi „`~5.525 GB/tok` model weights -> `~15.35 ms/tok` theoretical weight-read floor”. Kernele ze Strata dostrojono pod RTX 3090 z 82 SM.

**Mechanizm.**
1. **Geometria.** Minimalna liczba bloków wynosi teraz `2 · sm_count`, czyli 56 na RTX 3060. Wcześniej była stała 164, co odpowiadało dwóm blokom na SM karty RTX 3090. Przy `sm_count <= 32` warp dostaje 8 wierszy. Liczba wierszy na warp zmienia tylko geometrię: komentarz w kodzie mówi, że suma każdego wiersza jest tą samą sekwencją operacji, więc wyniki są bit-identyczne.
2. **Bez shared memory.** Wektor x nie jest kopiowany do smem. Każdy lane czyta go przez `__ldg(float4)` z L1 i L2, a wskaźniki wierszy zastępuje jedna baza plus krok. Dla N ≤ 4 096 blok ma 128 wątków zamiast 256, co dla `wo` daje 144 CTA na 28 SM.
3. **Selekcja expertów.** Siatka ma wymiary (wiersze, TOPK), a id expertu jest czytane na GPU z wyjścia routera. Wagi są adresowane przez tablicę wskaźników slotów, a pusty wskaźnik oznacza, że wynik policzy CPU.
4. **Half-warp dla down NVFP4.** K = 1 152 daje 144 słowa uint32 na wiersz. Przy 32 lanes piąta iteracja zostawia połowę warpa bez pracy, a 16 lanes kończy w 9 pełnych iteracjach.
5. **SwiGLU w MXFP8.** Liczy się raz w gate_up, bo wiersze gate i up są przeplecione w w13. Down czyta gotowe `E.act`, więc kernel nie potrzebuje smem.
6. **Kernel u2.** Lane czyta `uint2`, czyli cały blok 16 wartości, plus jeden bajt skali. Skala jest dekodowana arytmetycznie ([T11. Dekwantyzacja NVFP4 i MXFP8 w kafelku i prefill MoE na tensor cores](#t11-dekwantyzacja-nvfp4-i-mxfp8-w-kafelku-i-prefill-moe-na-tensor-cores)), więc kernel nie ma shared memory ani barier. Liczbę lanes na wiersz (16 dla gate_up, 8 dla down) ustala parametr szablonu.

**Efekt.** Ledger z [`5218f01ae59e`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/5218f01ae59e8f1de177c51f31ed46285e97d581) podaje dla poszczególnych kerneli:
- „`unembed` reached `2.531 ms` (`364 GB/s`), `proj+qkv` dropped `5.529 -> 5.340 ms`, `wo` dropped `2.063 -> 2.009 ms`”;
- half-warp: „`2.049 -> 1.940 ms` in CUPTI”;
- MXFP8: „dropping MXFP8 compute `1.026 -> 0.849 ms`”.

Cała część obliczeniowa: „compute union dropped `19.868 -> 19.026 ms/tok`”, a mediana pięciu zadań „`40.8 -> 41.9 tok/s`”. Ten sam ledger ocenia: „GPU compute kernels now running at `93-101%` of RTX 3060 `360.0 GB/s` peak DRAM”. Ledger z [`39c6ca980372`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/39c6ca9803727fc57f0dde70f85dddef1bb85bc3) podaje dolną granicę bez missów: „`49.5 tok/s` (`20.20 ms/tok`), `50.0 tok/s` (`20.02 ms/tok`) with `INK2_RPW=8 INK2_GEMV_MINB=56`”. Dla u2, GEMV K = 64 i dekodowania packed commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** u2 jest związany z kształtami tego modelu (`FF == 1152 && H == 2304`) i z `INK2_SEL_RPW = 2`. Przy innej wartości silnik po cichu wraca do starszego kernela. Kernele są blisko sufitu DRAM, więc dalsze zyski muszą przyjść z mniejszej liczby bajtów, a nie z lepszego kodu.

**Jak przenieść do innych silników.** Dotyczy każdego silnika decode na GPU. Liczbę bloków trzeba liczyć z liczby SM urządzenia, a nie przyjmować stałej. Małego wektora wejściowego nie warto kopiować do shared memory, bo i tak siedzi w L1 i L2, a staging tylko obniża occupancy. Liczbę lanes na wiersz najlepiej dobrać tak, żeby K dzieliło się bez ostatniej połowicznej iteracji. Aktywację warto fuzować w gate_up, jeśli wiersze gate i up leżą obok siebie.

**Przydatność dla unpolar.** Brak. To kernele CUDA dla decode. unpolar nie dekoduje tokenów, na iOS liczy na CPU, a na Macu używa kerneli Metal z ggml.

### T7. Cały token w jednym CUDA graph z argmaxem na GPU

![T7: Cały token w jednym CUDA graph z argmaxem na GPU](betelgeuse-ai--betelgeuse/t7.svg)

| | |
| --- | --- |
| Kategoria | `graphs-compilation` |
| Commity | [`970dae908bb2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/970dae908bb2f2e63f0ae010cb44ed132c7749db) jeden graf na token (Strata), [`39c6ca980372`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/39c6ca9803727fc57f0dde70f85dddef1bb85bc3) dwuetapowy argmax na GPU, [`5218f01ae59e`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/5218f01ae59e8f1de177c51f31ed46285e97d581) przypięte bufory, pominięcie kerneli ścieżki CPU, [`e16a2a7f2785`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e16a2a7f27851bcd0e6b27af3f490fd73b1e60e5) softcap w unembed i maska EOS na GPU, [`db1f05d1b5c5`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/db1f05d1b5c5174f38c2739878740a28205f7728) host wypisuje token, gdy GPU liczy następny, [`b42be84b909c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b42be84b909c3b8d9f354aad52a4c2d453a816aa) odbudowa grafu po zmianie puli, [`eba5fd4bf826`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/eba5fd4bf826389ee7df4f2c12f4d2cee705fa5a) przechwycenie grafu w przejściu faz |
| PR | Brak |
| unpolar | **brak**: unpolar nie generuje tokenów, więc nie ma pętli decode |

**Problem.** MoE ze stronicowaniem expertów jest dynamiczne: które experty, które sloty i ile kopii, zmienia się co token. Gdyby te decyzje były parametrami launchu, każdy token wymagałby nowego grafu albo tysiąca osobnych launchy z CPU. Po tokenie host kopiował też wszystkie logity, żeby wybrać argmax.

**Mechanizm.** Wszystko, co zależy od danych, leży w pamięci GPU:
- id expertów z routera;
- tablice wskaźników slotów;
- plan cache z liczbą kopii, którą `k_fetch` czyta na urządzeniu;
- doorbell ścieżki CPU, na który czeka `k_cpu_wait` w grafie.

Pozycję token czyta z `E.d_pos`. Silnik przechwytuje jeden graf przez `cudaStreamBeginCapture(cudaStreamPerThread, relaxed)` i odtwarza go co token przez `cudaGraphLaunch`. `invalidate_engine_graphs()` niszczy graf tylko wtedy, gdy zmieniają się argumenty kerneli: przy zmianie rozmiaru puli, wzroście KV albo zmianie liczby chunków uwagi. Na końcu grafu `k_logits_argmax_partial<<<160, 256>>>` i `kd_argmax_final` wybierają token, a remis rozstrzyga niższy indeks, jak w `std::max_element`. Do przypiętego bufora wracają 4 bajty, ale tylko przy greedy bez spekulacji. [`db1f05d1b5c5`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/db1f05d1b5c5174f38c2739878740a28205f7728) uruchamia graf tokenu k+1, zanim host wypisze token k.

**Efekt.** Ledger z [`39c6ca980372`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/39c6ca9803727fc57f0dde70f85dddef1bb85bc3): argmax „to transfer 4 bytes instead of `VOCAB * 4` bytes (~800 KB) per greedy decode token”, bez osobnego pomiaru czasu. CUPTI z [`5218f01ae59e`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/5218f01ae59e8f1de177c51f31ed46285e97d581): „(cutting `1015 -> 943` launches/tok)”. RESULTS z [`dc2c2bc839d5`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/dc2c2bc839d53f1df761e48bec4eb11ef1b48649): „KV grew from 4096 to 8192 cells; the phase transition was 427.6 ms and the decode graph was recaptured and ready.” Żaden przeczytany plik nie porównuje decode z grafem i bez niego.

**Koszty i ograniczenia.** Każda zmiana kształtu wymaga ponownego przechwycenia. Przez jeden commit ([`1ad27f03bcbb`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/1ad27f03bcbb2cfc036bfbd2b7abd7f719dc667a)) po zmniejszeniu puli silnik wyłączał graf, bo odtwarzanie starego grafu dawało nielegalny dostęp do pamięci ([T9. Elastyczny budżet VRAM między prefill, KV i pulą expertów](#t9-elastyczny-budżet-vram-między-prefill-kv-i-pulą-expertów)).

**Jak przenieść do innych silników.** Dotyczy silników z dynamicznym MoE lub cache wag na GPU. Decyzje należy wyrażać jako dane w pamięci urządzenia (tablice wskaźników, liczniki), a nie jako parametry launchu. Kernele powinny tolerować puste pozycje. Graf trzeba odbudowywać tylko przy zmianie kształtów. Greedy argmax na GPU to tania oszczędność przy dużym słowniku, tu 200 058 pozycji.

**Przydatność dla unpolar.** Brak. unpolar liczy jeden forward i softmax w float32 nad logitami kodów opcji. Nie ma ani pętli decode, ani próbkowania.

### T8. Fused GQA decode attention

![T8: Fused GQA decode attention](betelgeuse-ai--betelgeuse/t8.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`970dae908bb2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/970dae908bb2f2e63f0ae010cb44ed132c7749db) wprowadzenie (dodatek Betelgeuse w imporcie), [`e1e2119f884b`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e1e2119f884b2d03c8785101b2925380b613e77e) tymczasowo zastąpiony kernelem per głowa ze Strata, [`1ad27f03bcbb`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/1ad27f03bcbb2cfc036bfbd2b7abd7f719dc667a) przywrócony, [`e16a2a7f2785`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e16a2a7f27851bcd0e6b27af3f490fd73b1e60e5) chunki 64 pozycji dla warstw sliding window i wspólne redukcje trzech głów |
| PR | Brak |
| unpolar | **brak**: kernel tylko dla decode na CUDA |

**Problem.** Model ma 24 głowy query i 8 głów KV, czyli GQA (grouped-query attention) z trzema głowami query na jedną głowę KV. Kernel ze Strata miał siatkę (24, chunki), więc każdy wiersz K i V w cache był czytany trzy razy, raz na każdą głowę query z grupy.

**Mechanizm.** `k_attn_partial_gqa` ma siatkę (8, chunki) i 128 wątków. Blok ładuje do smem trzy wektory query głów 3g, 3g+1 i 3g+2. W fazie q·k 8 lanes obsługuje jedną pozycję. Każdy lane ładuje fragment wiersza K raz (`kv_ld4` od razu dekwantyzuje format KV) i liczy trzy iloczyny skalarne. Do logitu dochodzi bias pozycji względnej. Softmax jest liczony osobno dla każdej głowy w chunku. W fazie p·V jeden odczyt `float4` z V zasila trzy akumulatory. K8/V4 ma własną pętlę. Komentarz Strata w kodzie podaje, że sprawdzanie formatu wewnątrz pętli spowalniało kernel z 13,6 do 23,8 µs. Wyjście ma ten sam układ per głowa query co wcześniej, więc kernel scalający chunki się nie zmienia. [`e16a2a7f2785`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e16a2a7f27851bcd0e6b27af3f490fd73b1e60e5) dla warstw sliding window skraca chunk do 64 pozycji, co daje 128 bloków zamiast 32 przy oknie 1 024. Ten sam commit łączy redukcje max i sum trzech głów w jedną wymianę przez smem.

**Efekt.** RESULTS w [`970dae908bb2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/970dae908bb2f2e63f0ae010cb44ed132c7749db) (`gqa-decode-2026-11-23`, RTX 3060, ten sam plik binarny): „At 262,144 positions with K8/V4 it moves decode from 13.6 to 16.3 tok/s (+19.9%) while prefill stays at 468 pp/s. The gain is small at 8K-16K because attention is not the decode bottleneck there”. Przy 16K: „K8/V4 | 830.6 / 35.2 | 809.2 / 36.1 | -2.6% | +2.6%” i „i8r | 773.2 / 35.2 | 789.9 / 35.4 | +2.2% | +0.6%”. Według tego samego pliku „The fused GQA decode kernel cuts long-context decode KV traffic by about 3x”. Dla zmian z [`e16a2a7f2785`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e16a2a7f27851bcd0e6b27af3f490fd73b1e60e5) commit nie podaje pomiarów.

**Koszty i ograniczenia.** Zysk pojawia się dopiero przy długim kontekście. W trakcie dochodzenia nad rozbieżnością logitów kernel został na chwilę zastąpiony, co ledger w [`1ad27f03bcbb`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/1ad27f03bcbb2cfc036bfbd2b7abd7f719dc667a) ocenił tak: „It was a diagnostic mistake to replace it with Strata's per-head kernel during the numerical investigation; it has been restored.”

**Jak przenieść do innych silników.** Dotyczy każdego silnika z GQA lub MQA w decode. Trzeba sprawdzić, czy kernel decode czyta KV raz na grupę głów, czy raz na głowę. Przy 3 do 8 głowach query na głowę KV różnica w ruchu pamięci jest właśnie tym stosunkiem. Kernele FlashAttention w nowszych silnikach zwykle już grupują, ale własne kernele per głowa często nie.

**Przydatność dla unpolar.** Brak. Kernel dotyczy decode na CUDA. unpolar liczy prefill, ma tylko 6 warstw pełnej uwagi i n_ctx do 2 048, więc uwaga nie jest jego wąskim gardłem.

### T9. Elastyczny budżet VRAM między prefill, KV i pulą expertów

![T9: Elastyczny budżet VRAM między prefill, KV i pulą expertów](betelgeuse-ai--betelgeuse/t9.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`970dae908bb2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/970dae908bb2f2e63f0ae010cb44ed132c7749db) elastyczny workspace i uzupełnianie puli (Strata), [`87553e0a004a`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/87553e0a004ab3b3d8d40e2f7b58b769171f9ac5) cache fizycznych uchwytów VMM i telemetria przejścia, [`c4ad0e1387d5`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/c4ad0e1387d59c2c259b25c395c0884143ea7e1c) kompaktowanie ringów sliding window, [`5080bc35ab61`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/5080bc35ab6190f3abc940bd84b1b838041ce822) powrót do prostego uzupełniania w kolejności rezydencji, [`b42be84b909c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b42be84b909c3b8d9f354aad52a4c2d453a816aa) `gpu_fetch_rebuild` po zmniejszeniu puli, [`eba5fd4bf826`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/eba5fd4bf826389ee7df4f2c12f4d2cee705fa5a) tańsze przejście (graf przechwytywany w przejściu, aliasowanie buforów prefill) |
| PR | Brak |
| unpolar | **brak**: unpolar ma tylko prefill, nie ma fazy decode, której trzeba by oddać pamięć |

**Problem.** Prefill potrzebuje dużego workspace, a decode największej puli expertów. Audyt z [`d5474dc0f118`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/d5474dc0f118b58f42cdcd4c8098f260fd079796): „**Physical workspace at full chunk** | **2705.105 MiB** | **5167.984 MiB**” dla chunków 4 096 i 8 192. Do tego dochodzą „Sliding-window K/V at chunk 4096 | 318.75 MiB” i pełne KV, które rośnie z kontekstem.

**Mechanizm.** Bufory prefill od 8 MiB w górę są zarezerwowanymi zakresami VMM (wirtualna przestrzeń adresowa CUDA). `pf_map(T)` mapuje fizycznie tylko część proporcjonalną do długości chunku. Gdy brakuje VRAM, `pools_release()` oddaje sloty puli: najpierw MXFP8, potem ogon NVFP4. `pf_fit()` połowi chunk, aż do 256 tokenów. Na końcu promptu `pf_unmap()` wykonuje kolejno:
1. odmapowuje workspace (od [`87553e0a004a`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/87553e0a004ab3b3d8d40e2f7b58b769171f9ac5) fizyczne uchwyty zostają w cache do ponownego użycia, zamiast iść do `cuMemRelease`);
2. przycina ringi sliding window z `WINDOW + extra` do 1 024 komórek;
3. przywraca pulę MXFP8 do celu i oddaje resztę NVFP4;
4. dociąga experty w kolejności rezydencji ([T1. Rdzeń pętli rekurencyjnej przypięty w VRAM i plan rezydencji expertów](#t1-rdzeń-pętli-rekurencyjnej-przypięty-w-vram-i-plan-rezydencji-expertów));
5. odbudowuje stan GPU fetch;
6. przechwytuje graf decode (od [`eba5fd4bf826`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/eba5fd4bf826389ee7df4f2c12f4d2cee705fa5a)).

KV rośnie w krokach po 4 096 komórek. `kv_fit` mapuje kolejne komórki, a gdy brakuje VRAM, zmniejsza pule, co niszczy graf. [`b42be84b909c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b42be84b909c3b8d9f354aad52a4c2d453a816aa) po zmniejszeniu puli kopiuje tablice slotów z urządzenia do lustrzanych tablic hosta, zachowuje arenę i maskę fetch, a potem przechwytuje graf od nowa.

**Efekt.** PREFILL-SCALING z [`970dae908bb2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/970dae908bb2f2e63f0ae010cb44ed132c7749db) (prompt 16K + 512 tokenów w jednym uruchomieniu): przed stabilizacją „| 4,096 | .09 | 5.59 GiB | 22.658 s / 723.1 pp/s | 24.446 s / 20.9 tok/s | 47.104 s |”, po stabilizacji „| 1 | 23.726 s / 690.5 pp/s | 13.421 s / 38.1 tok/s | 37.147 s |”. Ten sam plik podaje: „After the prompt, the engine restored 310 NVFP4 and 14 MXFP8 experts (1.40 GiB) from the mapped checkpoint.” Te pomiary użyły archiwalnego promptu 16K, który później uznano za niespójny. RESULTS z [`b5365cc34f97`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b5365cc34f974f567fec7f0e6a0d0afe27757290) (spójny prompt 16 338 tokenów, K8/V4) przy chunku 4K podaje pulę „589-590 NVFP4 + 24 MXFP8” przed przejściem i „1,826-1,837 NVFP4 + 88 MXFP8” po nim, a samo przejście trwało „0.47-0.48 s”. RESULTS release z [`dc2c2bc839d5`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/dc2c2bc839d53f1df761e48bec4eb11ef1b48649): „Warm 16K phase transition | 203.4 ms”. Ledger z [`b42be84b909c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b42be84b909c3b8d9f354aad52a4c2d453a816aa) po poprawce: „it completed with 143 fetches, 241 slot hits, 143 evictions and no illegal access”.

**Koszty i ograniczenia.** Przejście kosztuje od kilkudziesięciu ms do pół sekundy, zależnie od chunku i tego, czy arena już istnieje. Zmiany rozmiaru puli niszczą graf, a odtworzenie starego grafu przez dwa commity dawało nielegalny dostęp do pamięci ([`e1e2119f884b`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e1e2119f884b2d03c8785101b2925380b613e77e), [`1ad27f03bcbb`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/1ad27f03bcbb2cfc036bfbd2b7abd7f719dc667a)). Ocenianie kandydatów przy uzupełnianiu puli (trasy promptu, koszt CPU) z [`87553e0a004a`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/87553e0a004ab3b3d8d40e2f7b58b769171f9ac5) cofnięto w [`5080bc35ab61`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/5080bc35ab6190f3abc940bd84b1b838041ce822), bo „did not change the ordinary decode result”.

**Jak przenieść do innych silników.** Dotyczy silników, które w tej samej pamięci akceleratora trzymają cache wag i bufory aktywacji. Workspace prefill warto zarezerwować jako przestrzeń wirtualną, mapować fizycznie według długości chunku i zwracać przed decode. Fizyczne uchwyty należy trzymać w cache, a nie zwalniać. Wzrost KV powinien pożyczać od cache wag w ustalonej kolejności. llama.cpp alokuje bufor obliczeń dla najgorszego ubatcha i nie oddaje go po prefill.

**Przydatność dla unpolar.** Brak. Praca unpolar to wyłącznie prefill (stan elementu, potem pytania), bez fazy, której trzeba by oddać pamięć. Bufor obliczeń 9,9 MB i scratch Accelerate 26,9 MB to inne mechanizmy niż pula expertów.

### T10. Strumieniowanie nierezydentnych expertów w prefill

![T10: Strumieniowanie nierezydentnych expertów w prefill](betelgeuse-ai--betelgeuse/t10.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`970dae908bb2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/970dae908bb2f2e63f0ae010cb44ed132c7749db) wprowadzenie (Strata: dwie połówki stagingu po 64 MiB), [`eba5fd4bf826`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/eba5fd4bf826389ee7df4f2c12f4d2cee705fa5a) kopia bezpośrednio z areny i równoległy memcpy |
| PR | Brak |
| unpolar | **brak**: strumieniuje experty do GPU, a unpolar nie ma expertów ani osobnej pamięci GPU |

**Problem.** Chunk promptu o długości 4 096 tokenów trafia w praktyce we wszystkie experty warstwy. Nierezydentnych nie da się liczyć na CPU w rozsądnym czasie, a w VRAM się nie mieszczą.

**Mechanizm.** Dla każdej warstwy grupowy GEMM najpierw liczy experty rezydentne. Brakujące idą partiami przez dwie połówki stagingu po 64 MiB, każda z buforem hosta i buforem urządzenia. CPU kopiuje części expertu z mmap do przypiętej połówki hosta. `cudaMemcpyAsync` przenosi je na strumieniu kopii do połówki urządzenia razem z tablicą wskaźników. Strumień obliczeń czeka na `ev_ready`, liczy GEMM partii i zapisuje `ev_free`. Połówki się zmieniają, więc kopia partii i+1 nakłada się na GEMM partii i. Od [`eba5fd4bf826`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/eba5fd4bf826389ee7df4f2c12f4d2cee705fa5a) partia, której części leżą ciągiem w przypiętej arenie ([T2. GPU fetch expertów z przypiętej areny w pamięci hosta](#t2-gpu-fetch-expertów-z-przypiętej-areny-w-pamięci-hosta)), jest kopiowana bezpośrednio, bez memcpy na CPU.

**Efekt.** PREFILL-SCALING z [`970dae908bb2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/970dae908bb2f2e63f0ae010cb44ed132c7749db) (prefiksy archiwalnego promptu 16K, każdy punkt raz, frakcja MXFP8 zmieniała się z chunkiem):
- „| 16,384 | 1,024 | .08 | 35.026 s | 467.8 pp/s | 1,700 NVFP4 + 80 MXFP8; 7.70 GiB | 7.2 MB/token |”;
- „| 16,384 | 4,096 | .09 | 22.549 s | 726.6 pp/s | 1,222 NVFP4 + 65 MXFP8; 5.59 GiB | 3.0 MB/token |”;
- „| 16,384 | 8,192 | .30 | 20.307 s | 806.8 pp/s | 482 NVFP4 + 112 MXFP8; 2.87 GiB | 2.7 MB/token |”.

RUN-DIFFERENCE z [`e1538e9954a1`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e1538e9954a191d352cae0697b5908b0e477c913) pokazuje koszt dla decode: „chunk 8192 with MX fraction 0.30 raised prefill to 847.5 pp/s but collapsed decode to 20.2 tok/s because the post-refill pool held only 56% of the experts.” Dla zmian z [`eba5fd4bf826`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/eba5fd4bf826389ee7df4f2c12f4d2cee705fa5a) commit nie podaje pomiarów.

**Koszty i ograniczenia.** Większy chunk rozkłada kopię każdego expertu na więcej tokenów, ale jego workspace wypiera sloty puli. Bez elastycznego uzupełniania ([T9. Elastyczny budżet VRAM między prefill, KV i pulą expertów](#t9-elastyczny-budżet-vram-między-prefill-kv-i-pulą-expertów)) cierpiał na tym decode. Serwer używa chunku 4 096. Komentarz w kodzie serwera z [`970dae908bb2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/970dae908bb2f2e63f0ae010cb44ed132c7749db): „4K chunks keep decode throughput; 8K hurts the post-prefill pool refill.”

**Jak przenieść do innych silników.** Dotyczy silników z offloadem MoE: w prefill kopiować brakujące experty partiami przez podwójny bufor i rozkładać koszt kopii na długość chunku. llama.cpp ma pokrewny mechanizm `op_offload`: dla batchy powyżej progu liczy operacje na wagach z pamięci hosta na urządzeniu. Nie robi jednak podwójnego bufora per expert.

**Przydatność dla unpolar.** Brak. Na iOS ggml liczy prefill na CPU wprost z mapowanego pliku, a na Macu pamięć jest zunifikowana.

### T11. Dekwantyzacja NVFP4 i MXFP8 w kafelku i prefill MoE na tensor cores

![T11: Dekwantyzacja NVFP4 i MXFP8 w kafelku i prefill MoE na tensor cores](betelgeuse-ai--betelgeuse/t11.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`970dae908bb2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/970dae908bb2f2e63f0ae010cb44ed132c7749db) wprowadzenie (Strata: `e2m1x2`, `e4m3x2`, `kb_moe_gemm_tc`, `kb_attn_tc`), [`e16a2a7f2785`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e16a2a7f27851bcd0e6b27af3f490fd73b1e60e5) skala e4m3 dekodowana arytmetycznie, [`eba5fd4bf826`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/eba5fd4bf826389ee7df4f2c12f4d2cee705fa5a) „native-lowbit”: dekodowanie packed i z tablicy w rejestrze, warianty BF16 i BN = 64, fused FP16 domyślnie na SM86, [`db1f05d1b5c5`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/db1f05d1b5c5174f38c2739878740a28205f7728) dekodowanie packed w GEMV decode, [`dc2c2bc839d5`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/dc2c2bc839d53f1df761e48bec4eb11ef1b48649) integracja w release v0.7.0 |
| PR | Brak |
| unpolar | **brak**: unpolar używa wyłącznie Q8_0, a formaty FP4 i FP8 są poza jego regułami |

**Problem.** Checkpoint ma experty w NVFP4 (wartości e2m1 ze skalą e4m3 na 16 kolumn) i MXFP8 (e4m3 ze skalą wykładniczą na 32 kolumny). RTX 3060 (SM86) nie ma natywnych tensor cores dla FP4. Notatka PREFILL-SCALING z [`970dae908bb2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/970dae908bb2f2e63f0ae010cb44ed132c7749db): „On this RTX 3060 (SM86), Blackwell-native NVFP4 tensor-core execution is unavailable.”

**Mechanizm.** `e2m1x2` przesuwa dwa 4-bitowe nibble na pozycje znaku, wykładnika i mantysy dwóch liczb fp16: `h = ((a & 0x00080008) << 12) | ((a & 0x00070007) << 9)`. Wynik to wartość e2m1 razy 2^-14, dokładna także dla subnormalnego 0,5. Czynnik 2^14 jest wliczony w tablicę skal bloku, więc nie ma tablicy wartości ani rozgałęzień. Dla e4m3 działa ten sam trik z czynnikiem 2^-8. Wersja packed z [`eba5fd4bf826`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/eba5fd4bf826389ee7df4f2c12f4d2cee705fa5a) składa 8 wartości z kilku operacji logicznych i dwóch `__byte_perm`. W prefill `kb_moe_plan` grupuje wiersze tokenów według expertu w kafelki po 64 wiersze, a `kb_gather_h` kopiuje je do fp16. Następnie `kb_moe_gemm_tc` liczy WMMA 16×16×16 na kafelku 64×128×32. Wagi dekoduje do fp16 w shared memory, a następny kafelek K wstępnie ładuje do rejestrów. Akumulacja jest w fp32, a współczynnik expertu mnożony na końcu. Wariant `FUSED` pomija połowy kafelka za ostatnim wierszem expertu. Komentarz w kodzie uzasadnia dokładność: „NVFP4 expert weights are exact in fp16 (e2m1 * e4m3 <= 2688, >= 2^-10, <= 6 significant bits ...); the activations are rounded to fp16 (2^-11 relative)”.

**Efekt.** Commity i PR nie podają pomiarów pojedynczych kerneli. Release v0.7.0 ([`dc2c2bc839d5`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/dc2c2bc839d53f1df761e48bec4eb11ef1b48649), `bel-server`) podaje tylko wynik dla całego prefill: „Cold uncached 16K prefill | 818.9 tok/s”, „Warm uncached 16K prefill | 1,232.8 tok/s”. PREFILL-SCALING sam zaznacza: „The current kernels are not proven to be at peak.”

**Koszty i ograniczenia.** Aktywacje są zaokrąglane do fp16. Szybki wariant jest domyślny tylko na SM86, a release jest budowany wyłącznie dla SM86, więc inne ścieżki nie są sprawdzane przez wydawany plik.

**Jak przenieść do innych silników.** Dotyczy silników, które czytają FP4 albo FP8 na GPU bez natywnego wsparcia (Ampere, Ada). Trik z umieszczaniem bitów w fp16 działa też na CPU: [T12. Experty na CPU z aktywacjami INT8 przez doorbell](#t12-experty-na-cpu-z-aktywacjami-int8-przez-doorbell) używa go dla MXFP8 z F16C. Warunek dokładności trzeba sprawdzić dla każdego formatu: iloczyn wartości i skali musi mieścić się w mantysie fp16.

**Przydatność dla unpolar.** Brak. unpolar może używać tylko Q8_0 (int8 ze skalą fp16 na 32 wartości), który ggml dekoduje trywialnie. Formaty poniżej Q8_0 są wykluczone.

### T12. Experty na CPU z aktywacjami INT8 przez doorbell

![T12: Experty na CPU z aktywacjami INT8 przez doorbell](betelgeuse-ai--betelgeuse/t12.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`970dae908bb2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/970dae908bb2f2e63f0ae010cb44ed132c7749db) wprowadzenie (kernele Strata; Betelgeuse rozdziela tylko wskaźniki wag i skal, żeby CPU czytał mapowany checkpoint), [`87553e0a004a`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/87553e0a004ab3b3d8d40e2f7b58b769171f9ac5) średni czas obsługi per format i warstwa, [`c4ad0e1387d5`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/c4ad0e1387d59c2c259b25c395c0884143ea7e1c) AVX-VNNI 256-bit i `INK2_CPU_HT`, [`5218f01ae59e`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/5218f01ae59e8f1de177c51f31ed46285e97d581) pominięcie ringu CPU na warstwach z GPU fetch |
| PR | Brak |
| unpolar | **brak**: to ścieżka x86 dla expertów, a ggml na ARM już liczy Q8_0 z aktywacjami INT8 |

**Problem.** Bez GPU fetch ([T2. GPU fetch expertów z przypiętej areny w pamięci hosta](#t2-gpu-fetch-expertów-z-przypiętej-areny-w-pamięci-hosta)) każdy nierezydentny expert trzeba policzyć na CPU w trakcie decode, bez dzielenia grafu CUDA.

**Mechanizm.** Graf decode zapisuje do doorbella w zmapowanej pamięci hosta wejście x, listę zadań i numer sekwencji. Wątki CPU są przypięte, po jednym na rdzeń, a pierwszy rdzeń jest zarezerwowany dla wątku silnika. Wątki czekają w pętli, liczą gate_up, SwiGLU z softcapem i down na wagach z mmap, a potem zapisują wynik i potwierdzenie. `k_cpu_wait` w grafie czeka na potwierdzenia i kopiuje wyniki przez `__ldcv`. Wariant z aktywacjami INT8 (`INK2_CPU_ACT=int8`):
- x jest kwantyzowane co 16 wartości (skala amax/127) i zapisane jako [parzyste | nieparzyste], żeby dolne i górne nibble wag trafiały w połówki bez przeplatania;
- wagi przechodzą przez `pshufb` na podwojone e2m1 plus 12, bez znaku, bo `vpdpbusd` mnoży u8 przez s8;
- każdy lane startuje od −12 × suma swoich czterech aktywacji, co usuwa przesunięcie;
- iloczyny liczy `vpdpbusd` (AVX-512 VNNI lub AVX-VNNI 256-bit od [`c4ad0e1387d5`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/c4ad0e1387d59c2c259b25c395c0884143ea7e1c)), a na samym AVX2 `vpmaddubsw`;
- na końcu wynik jest skalowany i akumulowany w fp32 przez FMA.

**Efekt.** RUN-DIFFERENCE z [`c4ad0e1387d5`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/c4ad0e1387d59c2c259b25c395c0884143ea7e1c) (`INK2_CPU_HT=1`, 10 wątków): „Python-cache prompt, 2048 generated: 29.18 and 30.91 tok/s, up from 26.24 tok/s with 5 workers”, ale „archived 16K + 512: ... (no decode change)”. Komentarz Strata w kodzie z [`970dae908bb2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/970dae908bb2f2e63f0ae010cb44ed132c7749db), mierzony na innym sprzęcie: „KL 6e-4 against the resident run (fp32: 1e-4), and since the fp32 kernel's prefetch and vpermps decode no faster ...: not the default.” Surowe dane w [`86cda879d53c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/86cda879d53c68cabf5558aab384f7b74f2ab230) dają 28,83 tok/s dla VNNI 256 i 28,48 tok/s dla AVX2 w pojedynczych przebiegach o różnych wyjściach. Żaden dokument ich nie interpretuje.

**Koszty i ograniczenia.** Strata nie uznała INT8 za domyślne, a serwer Betelgeuse mimo to wymusza `INK2_CPU_ACT=int8`. Żaden przeczytany plik nie zawiera porównania A/B Betelgeuse. Praca CPU konkuruje z PCIe o jednokanałową DDR4. Diagnostyka z [`bae53d688a14`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/bae53d688a14e839c019f608246b963b97d01bc0): „slowing CPU workers **1.35x - 1.78x** while simultaneously throttling PCIe H2D from `23.0 GB/s` down to **13.7 - 18.6 GB/s**”. Od włączenia GPU fetch ta ścieżka jest zapasowa.

**Jak przenieść do innych silników.** Dotyczy hybryd CPU+GPU dla MoE (llama.cpp z expertami na CPU, ktransformers). Doorbell w zmapowanej pamięci przechwycony w grafie zastępuje podział grafu na części GPU i CPU. Trik „+12 i start od −12·Σx” pozwala użyć instrukcji u8×s8 (`vpdpbusd`) dla wag ze znakiem. Na ARM SDOT mnoży s8×s8, więc tam nie jest potrzebny.

**Przydatność dla unpolar.** Brak. ggml na ARM liczy Q8_0 przez `vec_dot_q8_0_q8_0`, czyli już z aktywacjami INT8 i instrukcjami SDOT lub I8MM. Kernele Betelgeuse są dla x86 i dla expertów.

### T13. Kwantyzowany KV cache i8r i K8V4 z rotacją Hadamarda

![T13: Kwantyzowany KV cache i8r i K8V4 z rotacją Hadamarda](betelgeuse-ai--betelgeuse/t13.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`970dae908bb2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/970dae908bb2f2e63f0ae010cb44ed132c7749db) wprowadzenie (Strata: formaty i8, i8r, k8v4, k8v8), [`e1538e9954a1`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e1538e9954a191d352cae0697b5908b0e477c913) serwer mapuje `-ctk q8_0 -ctv q4_0` na K8V4, [`e16a2a7f2785`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e16a2a7f27851bcd0e6b27af3f490fd73b1e60e5) `wht128` na shufflach warpa, [`b23825de7f7c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b23825de7f7c0f081d07d6410617ea99fba28904) pomiar przy 128K |
| PR | Brak |
| unpolar | **częściowa**: KV unpolar ma 12,6 MB w 6 warstwach uwagi; K q8_0 i V q4_0 dałyby kilka MB marginesu pod limitem 130 MB, ale dryf odczytów musi zmieścić się w budżecie 0,01 |

**Problem.** Przy długim kontekście KV zabiera VRAM puli expertów. RESULTS z [`970dae908bb2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/970dae908bb2f2e63f0ae010cb44ed132c7749db): „The 3.19 GiB K8/V4 cache leaves about 5.6 GiB for experts” przy 262K pozycji.

**Mechanizm.** Komórka KV jednego wywołania warstwy ma 1 024 wartości K i 1 024 wartości V.
- **i8:** int8 ze skalą fp16 na 64 wartości (skala = max|x|/127).
- **i8r:** K, V i zapytanie q są przed kwantyzacją obracane macierzą Walsh-Hadamarda na każdej głowie, a wynik uwagi jest obracany z powrotem raz. H jest ortonormalna i symetryczna, więc (H·q)·(H·k) = q·k, a Σ p·(H·v) = H·Σ p·v.
- **K8V4:** K jako int8 bez rotacji, V obrócone i zapisane w 4 bitach ze skalą fp16 na 32 wartości (skala max|x|/7, kod clamp(±7) + 8). Według audytu z [`d5474dc0f118`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/d5474dc0f118b58f42cdcd4c8098f260fd079796) komórka ma „1,632 B total”.

Kwantyzacja odbywa się w kernelu zapisu tokenu: warp trzyma grupę 32 wartości, więc maksimum to `warp_max`, a pary 4-bitowe są pakowane przez `__shfl_down_sync`. Dekwantyzacja jest w kernelu uwagi (`kv_ld4`), z osobną pętlą dla K8V4. Interpretacja: rotacja rozprasza wartości odstające po 128 wymiarach głowy przed kwantyzacją grupową, co ma największe znaczenie dla 4-bitowego V.

**Efekt.** Ledger z [`b23825de7f7c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b23825de7f7c0f081d07d6410617ea99fba28904) (128K kontekstu, 128 tokenów decode): „128K `i8r` ... **23.8 tok/s** | 105.0 MB | `1574 + 64`” wobec „128K `k8v4` ... **28.6 tok/s** | 233.5 MB | `1677 + 70`”. Mniejszy KV zostawił ok. 100 slotów NVFP4 więcej. Przeczytane pliki nie zawierają pomiaru dokładności (KL, perplexity) dla żadnego formatu KV.

**Koszty i ograniczenia.** Dryf numeryczny nie jest zmierzony. Rotacja dodaje transformację Hadamarda na każdy token, którą [`e16a2a7f2785`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e16a2a7f27851bcd0e6b27af3f490fd73b1e60e5) przeniósł z siedmiu etapów przez smem na pięć etapów przez shuffle plus dwa przez smem.

**Jak przenieść do innych silników.** llama.cpp już obsługuje KV `q8_0` i `q4_0`, a na CPU kwantyzowane V wymaga flash attention. Elementem wartym przeniesienia jest rotacja Hadamarda przed kwantyzacją 4-bitowego V. Kroki: obrócić q i k tą samą macierzą per głowa (wyniki uwagi bez zmian), V obrócić przed zapisem, a wynik uwagi obrócić z powrotem raz. Szybka transformacja Walsh-Hadamarda dla 128 wymiarów kosztuje 7 etapów motylkowych.

**Przydatność dla unpolar.** Częściowa. KV cache na iOS ma 12,6 MB, bo tylko 6 z 24 warstw `qwen35` to pełna uwaga. Przy założeniu domyślnego F16 typ K `q8_0` (8,5 bita na wartość) i V `q4_0` (4,5 bita) zmniejszyłyby go do ok. 5,1 MB. Interpretacja: daje to ok. 7,5 MB więcej marginesu pod limitem 130 MB. Dziś margines to 11,1 MB przy `n_ubatch` 64, a przy `n_ubatch` 128 tylko 2,32 MB. Przeszkodą jest numeryka: różnica między platformami zużywa już 9,675e-03 z budżetu 0,01 dla odczytów, więc dryf z KV musiałby być bardzo mały. Następny krok: w `BasalRuntime` ustawić `type_k = q8_0`, `type_v = q4_0` z włączonym flash attention i zmierzyć na floor iPhone trzy świeże procesy. Mierzyć szczytowy `phys_footprint`, ms na element i odchylenie odczytów od referencji. Najpierw warto spróbować samego K `q8_0`, który ma mniejszy dryf. Rotację Hadamarda trzeba by sprawdzić w przypiętej wersji llama.cpp i ewentualnie przenieść osobno.

### T14. DSpark z dokładną weryfikacją wsadową i drafterem low-bit

![T14: DSpark z dokładną weryfikacją wsadową i drafterem low-bit](betelgeuse-ai--betelgeuse/t14.svg)

| | |
| --- | --- |
| Kategoria | `speculative-decoding` |
| Commity | [`4d8f73c36163`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/4d8f73c36163a5aa22000b60f17ff28ffe6c2e39) weryfikacja 2–3 wierszy na starym drafterze, [`e5e3a3fc68cd`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e5e3a3fc68cdf68922333bb270871339995733e4) natywny DSpark, [`3c71dfe58a80`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/3c71dfe58a8088d5b27e8429c7f9d4b60f58b556) weryfikacja wsadowa, [`bae53d688a14`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/bae53d688a14e839c019f608246b963b97d01bc0) diagnoza rozbieżności, [`9fc546160833`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/9fc546160833ec11fedcc7d794ffc3df2bd6dcfb) przebudowa kerneli do zgodności bit w bit, [`5a774bfbde16`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/5a774bfbde1656a2679bacd5ca900183b5c6ec85) drafter low-bit i skompresowane DraftKV, [`8944c5909049`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/8944c59090490e3b3b8175de6e0fee481a5dd5c8) oracle w weryfikacji wsadowej, [`8aa226f46abb`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/8aa226f46abbb08de215ccbda8fd1b8ef7e9dfd4) audyt sufitu sprzętowego, [`ea3d467db9ff`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/ea3d467db9ffdaa693e15a1694a7e9b5f01a2658) scalenie do main |
| PR | Brak |
| unpolar | **brak**: unpolar niczego nie generuje |

**Problem.** Przy wagach stronicowanych przez PCIe spekulacja mogłaby pomóc tak: model docelowy sprawdza kilka tokenów draftu w jednym przebiegu, a każdy potrzebny expert pobiera raz dla wszystkich wierszy.

**Mechanizm.**
- **Drafter.** To sidecar `mtp.safetensors` dostarczany z checkpointem: 3 warstwy, wejście z czterech punktów modelu docelowego i głowica Markowa. Wariant „folded” wylicza iloczyn U·W raz, co kosztuje +102 MiB VRAM, ale skraca projekcję na słownik.
- **Weryfikacja wsadowa.** Anchor i do 7 propozycji przechodzą przez 48 wywołań jako osobne wiersze. W każdym wywołaniu top-8 wszystkich wierszy jest sumowane, każdy unikalny expert jest pobierany raz i czytany raz na kafelek dla wszystkich wierszy.
- **Wycofanie odrzuconych tokenów.** Nic nie jest kopiowane: K/V idą w nieużywany ogon zakresu VMM, a front przesuwa się tylko o przyjęty prefiks. Liczniki dLFU i KV draftu aktualizują tylko przyjęte wiersze.
- **Zgodność bit w bit.** [`bae53d688a14`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/bae53d688a14e839c019f608246b963b97d01bc0) ustalił, że rozbieżność z sekwencyjną weryfikacją wynikała z kolejności sumowania. [`9fc546160833`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/9fc546160833ec11fedcc7d794ffc3df2bd6dcfb) przebudował kernele tak, żeby redukowały w tej samej kolejności co decode.
- **Drafter low-bit ([`5a774bfbde16`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/5a774bfbde1656a2679bacd5ca900183b5c6ec85)).** Wagi draftu są kwantyzowane na hoście do grup 32 (W4A8 z `__dp4a`). Tablica W1 (98,16 MiB) trafia do zmapowanej pamięci hosta, bo każdy krok czyta z niej jeden wiersz. DraftKV jest w INT4 z opcjonalną rotacją Hadamarda, a margines grafu weryfikacji spada z 96 do 32 MiB. Zwolniona VRAM wraca do puli expertów; modelu docelowego nikt nie zmienia.

**Efekt.** REPORT z [`e5e3a3fc68cd`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e5e3a3fc68cdf68922333bb270871339995733e4): „DSpark disabled | 49.58” wobec „Folded 7 | 39.44 | 9.46” oraz „The sequential verifier still runs one target step per generated token after the first, so it remains slower than ordinary decode”. DIAGNOSTIC z [`bae53d688a14`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/bae53d688a14e839c019f608246b963b97d01bc0): „Nonresident experts are heavily cold singletons (`m=1` is **87.9%** at width 1, **79.2%** at width 3, **67.7%** at width 7)” i „committed tokens rise only **1.51x** from `width=1` to `width=7` (`1.70 -> 2.57`), while unique nonresident experts rise **4.55x**”. REBUILD z [`9fc546160833`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/9fc546160833ec11fedcc7d794ffc3df2bd6dcfb): „The 512-token 16K audit matched all 696 full vocabulary rows and 33,408 visits exactly”, „Rebuilt native, folded width 1 | 39.94” wobec „Ordinary decode with CPU oracle | 50.24 | 42.89”, wniosek: „Sequential remains the default.” REPORT z [`5a774bfbde16`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/5a774bfbde1656a2679bacd5ca900183b5c6ec85) (16K, szerokość 7): „**+6.52 tok/s (+17.7%)**” z 36,74 do 43,26 tok/s, przy zwykłym decode 44,13, oraz „Net recovered pool residency: **`~610 - 650 MiB`**”. AUDIT z [`8aa226f46abb`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/8aa226f46abbb08de215ccbda8fd1b8ef7e9dfd4): „**70 committed tok/s is a plausible engineering target for an optional compressed ordinary-decoding profile. It is unproven on this GPU.**”

**Koszty i ograniczenia.** DSpark jest opcjonalny i wyklucza się z MLA/CISA. Weryfikacja na CPU singletonów ([`48b6c150a001`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/48b6c150a00127ff4b7f009f65b5861285ea50dd)) została odrzucona: „The measured gains did not justify another cache owner”. Handover: „The audit shows width zero is often best”.

**Jak przenieść do innych silników.** Dotyczy silników ze stronicowaniem wag. Przed wdrożeniem spekulacji trzeba zmierzyć, ile razy zimny expert powtarza się między wierszami jednej rundy. Jeśli to głównie singletony, wspólny fetch nic nie da, a każdy odrzucony wiersz dokłada transfer. Kompresja draftera, żeby oddać pamięć cache modelu docelowego, działa niezależnie od akceptacji. Weryfikacja wsadowa musi redukować w tej samej kolejności co decode, inaczej greedy rozjedzie się przy remisach.

**Przydatność dla unpolar.** Brak. unpolar liczy jeden forward i softmax nad kodami opcji, więc nie ma żadnych tokenów do przewidywania.

### T15. ngram-mod bez modelu draftującego

![T15: ngram-mod bez modelu draftującego](betelgeuse-ai--betelgeuse/t15.svg)

| | |
| --- | --- |
| Kategoria | `speculative-decoding` |
| Commity | [`52f285cf02f5`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/52f285cf02f5d5bcbe885a09a5137c567fdda5ed) wprowadzenie w natywnym silniku |
| PR | Brak |
| unpolar | **brak**: unpolar niczego nie generuje |

**Problem.** DSpark zajmuje 170–704 MiB VRAM i nie łączy się z MLA. Tekst z powtórzeniami (kod, szablony, cytowanie promptu) można przewidywać bez modelu.

**Mechanizm.** Tablica ma 4 194 304 wpisy int32 (16 MiB) i układ jak `common_ngram_mod` z llama.cpp. Klucz to hash wielomianowy ostatnich `n_match` tokenów, a wpis to token, który poprzednio wystąpił po tym n-gramie. Ostatni zapis wygrywa i nie ma sprawdzania kolizji. Tablica jest czyszczona dla każdego requestu i wypełniana promptem, a potem każdym przyjętym tokenem. Draft to łańcuch do 7 propozycji, bo blok weryfikacji ma 8 wierszy. Weryfikacja idzie jednym przebiegiem `forward_prefill`: greedy przyjmuje prefiks zgodny z modelem, a sampling stosuje regułę akceptacji ze spekulacyjnego próbkowania. Strażnik zysku porównuje średnią kroczącą ms na token rund spekulacyjnych i zwykłych kroków. Jeśli spekulacja nie jest co najmniej 5% szybsza (`SPEC_MIN_GAIN`), reszta odpowiedzi idzie zwykłym decode.

**Efekt.** Commity i PR nie podają pomiarów. RELEASE_NOTES-0.9.0: „Native ngram-mod has a fixed 16 MiB cache. Long-context quality and speed have not been established.”

**Koszty i ograniczenia.** 16 MiB pamięci hosta. Wyklucza się z DSpark i z rzadką CISA, bo „rejected proposals can invalidate chunk summaries”.

**Jak przenieść do innych silników.** Sam ngram-mod pochodzi z llama.cpp. Wartym przeniesienia elementem Betelgeuse jest strażnik zysku, który wyłącza spekulację w trakcie odpowiedzi, gdy przestaje się opłacać. Przy wagach stronicowanych ma to znaczenie, bo każdy odrzucony wiersz kosztuje transfer ([T14. DSpark z dokładną weryfikacją wsadową i drafterem low-bit](#t14-dspark-z-dokładną-weryfikacją-wsadową-i-drafterem-low-bit)).

**Przydatność dla unpolar.** Brak. Nie ma generowania.

### T16. MLA V2 i rzadka uwaga CISA na latentnym KV

![T16: MLA V2 i rzadka uwaga CISA na latentnym KV](betelgeuse-ai--betelgeuse/t16.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`d1d9f22cd9b5`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/d1d9f22cd9b521c6018d21d9b2641dffb2c0bcc8) wprowadzenie (MLA V2, CISA, zapis i odtwarzanie stanu promptu), [`ea3d467db9ff`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/ea3d467db9ffdaa693e15a1694a7e9b5f01a2658) scalenie do main, [`52f285cf02f5`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/52f285cf02f5d5bcbe885a09a5137c567fdda5ed) ngram-mod dopuszczony z gęstym MLA |
| PR | Brak |
| unpolar | **brak**: kompresja KV dla kontekstu 128K+ wymaga projekcji wyuczonej na modelu, a unpolar ma n_ctx do 2 048 i nie może zmieniać modelu |

**Problem.** Przy 262K kontekstu KV ośmiu globalnych wywołań uwagi wypiera z VRAM experty, a decode spada do „15.8 tok/s” przy 262K i K8/V4 (ledger z [`b23825de7f7c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b23825de7f7c0f081d07d6410617ea99fba28904)).

**Mechanizm.** MLA (multi-head latent attention, uwaga na skompresowanej reprezentacji K i V) jest tu dodane do gotowego modelu, który go nie miał. Dotyczy tylko ośmiu globalnych wywołań. Wspólny wektor K i V (2 048 wymiarów) jest centrowany średnią μ, rzutowany macierzą P do r wymiarów (tu 512, baza policzona offline i opublikowana jako `Betelgeuse-AI/Inkling-2-Mini-MLA`) i zapisywany w FP8 E4M3 ze skalą na grupę. Zapytanie jest „pochłaniane”: `q_lat = (q · Rk) / √128`, więc logity liczy się wprost na latencie. Utracony człon średniej klucza trafia do logitu sinka. V jest odtwarzane po softmax: `o = masa · μ_v + (Σ w · c) · Rv`.

CISA (hierarchiczny rzadki wybór bloków) dzieli historię na bloki po 64 tokeny ze średnimi czterech pod-bloków. Zgrubne wyniki liczy WMMA na tensor cores. Krótka lista 2 × top-k przechodzi dokładny ranking, którego logity są zapamiętywane i potem użyte ponownie zamiast liczenia od nowa. Uwaga czyta 32 bloki plus okno 1 024 ostatnich pozycji. Zapis stanu promptu pozwala raz zrobić prefill 262K i powtarzać eksperymenty decode.

**Efekt.** Handover z [`a6bc8a4ad41d`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/a6bc8a4ad41d555103a070894155cc52c943c965): „about 3.06x global KV compression at 128K using a rank-512 FP8 latent representation (1.59 GiB to 0.52 GiB). It is excluded from v0.8.0 because retrieval quality is unresolved.” AUDIT z [`d1d9f22cd9b5`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/d1d9f22cd9b521c6018d21d9b2641dffb2c0bcc8): „The historical 262K mixed run retrieved 5/5 at 25.6 committed tok/s”, przy celu „The 45–50 tok/s target needs 20.0–22.2 ms/token.” Jakość: „Slot 23 rank-512 FP8 latent dense | 0/5”, „All eight rank-384 FP8 sparse | 0/5”, „Mixed versus native on the same native token sequence had KL 0.123, mean logit RMSE 2.48 and 63/64 top-1 agreement.” CISA: „At rank 512 FP8, baseline selection was 503 us ... Gather took 319 us”, a ponowne użycie logitów „reduced gather to 248 us”.

**Koszty i ograniczenia.** Handover: „The blocking issue is retrieval correctness, not throughput.” Wywołanie 23 nie znosi ranku 512, więc profil 262K trzyma dwa wywołania w natywnym KV. Zmiana ranku lub maski wymaga nowego prefill. MLA wyklucza się z DSpark.

**Jak przenieść do innych silników.** Dotyczy silników GQA z bardzo długim kontekstem. Projekcję PCA-podobną liczy się offline na aktywacjach, a zapytanie pochłania się, żeby nie odtwarzać K. Wybór bloków działa najpierw zgrubnie, potem dokładnie z ponownym użyciem logitów. Warunek: test wyszukiwania na każdym wywołaniu osobno, bo błąd rekonstrukcji różni się między warstwami (AUDIT: „slot 23 V reconstruction NRMSE of 65.4% at rank 512 before quantization, versus 41.8% at slot 47”).

**Przydatność dla unpolar.** Brak. KV unpolar ma 12,6 MB przy n_ctx 1 024, więc kompresja dla kontekstu 128K nie ma tu zastosowania. Baza projekcji to też pochodna modelu, a reguły dopuszczają tylko przycięcie słownika i ucznia z distillation.

### T17. Stronicowanie expertów GGUF z NVMe przez doorbell na GPU

![T17: Stronicowanie expertów GGUF z NVMe przez doorbell na GPU](betelgeuse-ai--betelgeuse/t17.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`119f7a015e02`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/119f7a015e0256afd40e8d77762768806e710895) port silnika (pula slotów, operacje KICK i WAIT w ggml, wątek doorbell), [`061ee24dcfb0`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/061ee24dcfb0efdd46a89ac9f25cf7deca546f8c) poprawka stagingu embeddingu, [`0703ea4be294`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/0703ea4be2947b9926c77f15858591542865cef8) i [`d7d60603142d`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/d7d60603142db40370e3f2a06950934d2f9d7301) GGUF w wielu shardach, [`b6e87c585b4e`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b6e87c585b4e9bb6730c198dab1ee04fecf3bdc0) mniej barier i alokacji w gorącej pętli, [`0bd691f45505`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/0bd691f455059c766b9b782ceca8c1f69f2b8bdc) pętla zbierania wyników bez deadlocka, [`e4a738930f45`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e4a738930f45f4da7111a00104b1d68c279f3130) powrót do aktywnego czekania `_mm_pause` |
| PR | Brak |
| unpolar | **brak**: model unpolar mieści się w mapowaniu, nie ma expertów do stronicowania |

**Problem.** Qwen3.8-Flash-Next UD-IQ2_XS (48 warstw × 512 expertów, top-10) ma 47 GB wag, a maszyna 12 GB VRAM i 16 GB RAM w cgroup 14 GB. Oficjalny llama.cpp v1.0.0 z `-cmoe` w tym samym cgroup ([`b7afdebd2a18`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b7afdebd2a1851d337fac3409fb79ab948060565)): „decode 0.128 tok/s (491.0 s / 64 tokens, 7.79 s/token)”, „dominated by I/O thrash (466 GB read_bytes in ~8 min ...)”.

**Mechanizm.** Dense trunk, uwaga, router, shared experty i KV są zwykłymi tensorami w VRAM. Experty routowane mieszkają w puli slotów per warstwa (`pool_gate/up/down[il]`) z dodatkowym zerowym slotem-wartownikiem i tablicą `slot_table`. Wartownik jest konieczny: „Mapping it to -1 instead makes get_rows read out of bounds and silently corrupts the whole layer”. `build_moe_ffn` podmienia tensory expertów na pulę i dodaje operację, która zamienia id expertów na id slotów; `MUL_MAT_ID` indeksuje pulę.

W decode działa doorbell:
1. Kernel KICK (1 blok, 1 024 wątki) przy samych trafieniach tylko zapisuje sloty.
2. Przy missie publikuje plan w `DoorbellPlan` w pamięci `cudaHostAllocMapped` i ustawia `state = 1`.
3. Wątek CPU stale odpytuje 48 doorbelli, wybiera ofiary LRU według znaczników dotknięć zapisanych przez GPU i wydaje odczyty dla całej warstwy na `io_uring`.
4. W tym czasie graf liczy shared expert FFN.
5. Kernel WAIT kopiuje każdy expert ze stagingu do slotu zaraz po jego CQE, gdy kolejne odczyty jeszcze trwają.

Prefill dzieli batch na kawałki po 8 tokenów, żeby zmieścić się w limicie planu. Operacje KICK i WAIT dają się przechwycić w grafie CUDA przy jednym tokenie.

**Efekt.** M8 ([`cf6f73a8f267`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/cf6f73a8f267ee510846a94722b968184afb09f2), 4 000 slotów, arena 6 GiB): decode „6.5 tok/s” / „5.51” / „5.68”. M80 ([`339cfc47d61f`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/339cfc47d61f3d6b2f2b1e440d884f5574d46114)) po wszystkich zmianach z [T18. Ścieżka odczytu NVMe: pack 4 KiB, O_DIRECT i sortowanie po offsecie](#t18-ścieżka-odczytu-nvme-pack-4-kib-o_direct-i-sortowanie-po-offsecie)–[T21. Kontrola page cache w cgroup: bez prefaultu i zrzut mapowań](#t21-kontrola-page-cache-w-cgroup-bez-prefaultu-i-zrzut-mapowań) i defragmentacji pliku pack: „TG=12.910403/13.357546/13.658747”. Te liczby mierzą cały silnik, nie sam doorbell. fluxaeros.md z [`119f7a015e02`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/119f7a015e0256afd40e8d77762768806e710895) przypomina: „20+ tok/s is a warm repeated-workload result, not a cold-start guarantee.”

**Koszty i ograniczenia.** Jeden rdzeń CPU stale aktywnie czeka, a kernel WAIT czeka na pamięci hosta. Dwie próby usunięcia aktywnego czekania w pętli zbierania wyników ([`3db5c05a3b72`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/3db5c05a3b722de43bdfb5700892af32fa360a10), [`1609089eda4e`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/1609089eda4e6683543ce3bc423fca7477021ae4)) kończyły się deadlockiem w prefill i zostały cofnięte. Licznik `spec_ring_inflight` z [`0bd691f45505`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/0bd691f455059c766b9b782ceca8c1f69f2b8bdc) zbił iteracje pustej pętli z „n=125,095,052 -> 15,206 (-99.99%)” (M30, [`01f15f19bba7`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/01f15f19bba74af35ab23386a25777cc555dec46)), ale TG pozostało „6.96 / 6.96 / 6.88”. Uśpienie wątku między skanami ([`fa375a8900d0`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/fa375a8900d031af7c3efa6fbd977a4c44495761)) cofnięto w [`e4a738930f45`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e4a738930f45f4da7111a00104b1d68c279f3130), bo wątek przegapiał krótkie okna. Jeden proces obsługuje jeden stronicowany kontekst. Operacje działają tylko na CUDA, a backend CPU się na nich zatrzymuje.

**Jak przenieść do innych silników.** Dotyczy silników na bazie llama.cpp z modelem MoE większym niż RAM. Decyzję o missie podejmuje kernel na GPU i publikuje ją do zmapowanej pamięci, więc graf decode nie musi się dzielić, a odczyty dysku startują bez synchronizacji strumienia. Kopia expertu zaraz po jego CQE, a nie po całej warstwie, oraz shared expert liczony w czasie oczekiwania wypełniają przerwę. Warunek: wartownik zamiast −1 dla nierezydentnych expertów.

**Przydatność dla unpolar.** Brak. Model `pico-t` ma 575 MB i cały jest mapowany. ggml czyta wagi wprost z mapowania, bez stronicowania expertów.

### T18. Ścieżka odczytu NVMe: pack 4 KiB, O_DIRECT i sortowanie po offsecie

![T18: Ścieżka odczytu NVMe: pack 4 KiB, O_DIRECT i sortowanie po offsecie](betelgeuse-ai--betelgeuse/t18.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`88b51b866ab7`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/88b51b866ab7a29d43d74873d585b8f982fa11fc) pack v4 z krokiem 4 KiB, [`1b35bd1877fc`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/1b35bd1877fc1c76ff21353d769c3360af23b6fa) odczyty posortowane po offsecie i eventy zwalniania stagingu, [`09978b2b4fe0`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/09978b2b4fe008ef74a69f03997c199df941ea03) i [`746ac6621534`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/746ac662153453d253d7fed809237c56026bd06c) łączenie sąsiednich odczytów, [`81329b56ba20`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/81329b56ba2048c334a51445ff25b62d80b6f463) i [`791098f9850a`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/791098f9850a9cbc6ba3471941808a3b7b703afe) liczniki ścieżki odczytu, [`13b69fdde293`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/13b69fdde293a1e89dc9890098241dfba111da2e) `MOE_DEMAND_DIRECT=1`, [`0f3331c369fc`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/0f3331c369fcdf7ad9bf28f4cf6b1110174706ec) histogram czasów CQE |
| PR | Brak |
| unpolar | **brak**: dotyczy odczytów z dysku wag większych niż RAM |

**Problem.** Expert w GGUF to trzy zakresy (gate, up, down) w trzech różnych tensorach, a ich granice nie są wyrównane do stron. Odczyt O_DIRECT wymaga wyrównania, więc każdy expert to trzy odczyty z naddatkiem.

**Mechanizm.** Pack (`tools/moe_pack.py`) kopiuje bajty gate, up i down każdego expertu bez zmian do jednego bloku i zapisuje SHA-256. Wersja v4 ([`88b51b866ab7`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/88b51b866ab7a29d43d74873d585b8f982fa11fc)) dopełnia każdy blok do wielokrotności 4 096 B, więc expert to jeden wyrównany odczyt. [`1b35bd1877fc`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/1b35bd1877fc1c76ff21353d769c3360af23b6fa) zbiera wszystkie odczyty warstwy, sortuje je po (fd, offset) i wysyła jednym `io_uring_submit`. Każdy slot stagingu ma event zwalniany po kopii H2D zamiast synchronizacji strumienia. Pliki są otwarte z O_DIRECT, ale domyślna ścieżka odczytów na żądanie w trybie pack używała **buforowanego** deskryptora (`pack_loc` zwraca `pack_fd_buf()`). [`13b69fdde293`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/13b69fdde293a1e89dc9890098241dfba111da2e) dodał `MOE_DEMAND_DIRECT=1`, który kieruje je na O_DIRECT. Łączenie sąsiednich odczytów ([`09978b2b4fe0`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/09978b2b4fe008ef74a69f03997c199df941ea03)) działa tylko dla GGUF bez pack. Zakresy do 4 MiB z przerwą do 2 MiB idą jednym odczytem do bufora pośredniego, a potem memcpy rozdziela experty do slotów.

**Efekt.** M9 ([`b26c20197a32`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b26c20197a32eeed4d1a8b5e17943d1816478bce)): „[doorbell] reads at ~0.6–1.0 ms/expert (vs 1.2–1.4 scattered GGUF reads)”. M10 ([`1b35bd1877fc`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/1b35bd1877fc1c76ff21353d769c3360af23b6fa)): „Direct `.gguf` read latency verified in the benchmark: 0.57-0.74 ms/expert (vs 1.2-1.4 before ...)”, ale ten pomiar miał włączony PREKICK. M32 ([`1f81a3af1369`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/1f81a3af13690def5d28cf9db338a9a14b81e9e3)): „nvme_submit_syscall_us = 21,192,646 us (21.19 s, io_uring_submit io-wq block)” i „KEY FINDING: buffered fd_pack_buf_ submit path (io-wq congestion) costs 21 s/session (~280 us per miss) AND yields 0 page-cache hits (42 GB working set)”. M33 ([`0e0901592024`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/0e090159202435f0f3e5d69171977be4da808b9c)): „nvme_submit_syscall_us 21.19 s -> 41.92 ms”, przy zachowanej zgodności bajtowej „472/472 parity”. Łączenie (M11, [`a3bb0768bdb0`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/a3bb0768bdb0f5fe379d329b01263a19e6ee946d)): „76,266 -> 65,585 SQEs = 14.0% reduction”, ale ocena w [`746ac6621534`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/746ac662153453d253d7fed809237c56026bd06c) brzmi: „coalescing WITH the memcpy costs CPU and measured SLOWER than the M10 scattered-read path on cold PP”. Defragmentacja pack w M80 ([`339cfc47d61f`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/339cfc47d61f3d6b2f2b1e440d884f5574d46114)): „Pack 13,496 -> 8 extents”, a przepustowość odczytów losowych przy QD 1–32 wzrosła z 1,33–1,55 do 1,78–2,10 GB/s.

**Koszty i ograniczenia.** Pack to druga kopia 42 GB na dysku. Dokumenty misji M27–M29 twierdziły, że wszystkie odczyty idą przez O_DIRECT, co obaliły dopiero liczniki deskryptorów w M31–M32. Odczyty warstwy idą przy płytkiej kolejce: w M83 ([`b8114cd35331`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b8114cd35331d26e4bf3797f9b9e7580bf837b31)) „QD1 was 28.63% of reads and 31.61% of measured CQE wait”.

**Jak przenieść do innych silników.** Dotyczy silników, które czytają wagi z SSD, gdy nie mieszczą się w RAM: llama.cpp z mmap na zbyt małej pamięci, podejście „LLM in a flash”. Kroki:
1. Przepakować wagi expertu w jeden ciągły blok z krokiem wyrównanym do 4 KiB.
2. Używać O_DIRECT, gdy zbiór roboczy przekracza page cache. Buforowany `io_uring` przy missach w page cache przenosi pracę na wątki io-wq i blokuje submit.
3. Sortować odczyty jednej partii po offsecie.
4. Zmierzyć, którym deskryptorem odczyty naprawdę idą.

**Przydatność dla unpolar.** Brak. Model unpolar mieści się w pamięci i jest czytany przez mmap. Dysk nie leży na ścieżce krytycznej elementu.

### T19. Victim cache expertów w RAM: wyłączny DtoH i podział Fate

![T19: Victim cache expertów w RAM: wyłączny DtoH i podział Fate](betelgeuse-ai--betelgeuse/t19.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`59bb9252c113`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/59bb9252c113a8b85c041cf601e192cc34c369b4) cache dla GGUF bez pack, [`4a5c176f2abf`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/4a5c176f2abf3928fe6b9a9ecea8ece4d4b5962d), [`e6f60e689ce7`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e6f60e689ce7994fdb686a30de974fda99a8f607) i [`2588e2f67cf7`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/2588e2f67cf75b7f78d28864acb565d13961bbba) poprawki zapisu do areny, [`1c772de85e81`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/1c772de85e816a1f46d87e1270e8e496dc28f0f1) DtoH na strumieniu workera, [`bbbd75de01a3`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/bbbd75de01a318e8009c788100b8e67e6dee7520) wypełnianie ze stagingu (cofnięte w [`7004670dd457`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/7004670dd457c9537b2af443bc85d8cf33ba89fc), przywrócone w [`5608789a894a`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/5608789a894ae8e332a97b0656d4526bd663f3bb)), [`627571fdc886`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/627571fdc886db26f54a17d9588683525daf8512) staging bez write-combined, [`2f5207e32ce4`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/2f5207e32ce48e5cea737fb9387d70910fe072cb) nieblokujący wyłączny DtoH, [`e770204fc8f3`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e770204fc8f3a77fe197bd1058bbd4c00be4a492) i [`8ae2a189c388`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/8ae2a189c3885195d0cc3334cbdbf6460351760c) poprawki deadlocka i zamrożonych slotów, [`91ca6aabb5c2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/91ca6aabb5c24b4bcfaf39b84cd2976c7959e45f) Fate, [`88043afcd02c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/88043afcd02c57224cb69337ee2aebd7495239ee) Fate dla VRAM (wyłączone w [`b90ba2d2b352`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b90ba2d2b352a865277d741c063e967380b0a911)), [`739f7bc00d4e`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/739f7bc00d4e789b936593eafab94b02f4244e00) pominięcie zbędnego DtoH, [`3ce04ac2a041`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/3ce04ac2a041f1efdbc647b2ac66d878a62a9917) przypinanie trafień (cofnięte w [`6115494e4cc3`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/6115494e4cc3144620da6fa1759a80cf17f1357c)), [`edbc6b3d245c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/edbc6b3d245cd0b18c70d40b16a36ac4b0069345) i [`3c8b666ae5a2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/3c8b666ae5a23c6a32c9b53d11b1d5557be303a2) ochrona źródeł DMA, [`76ee24da94e7`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/76ee24da94e774bfe77abfffd02891353cdf8abf) TinyLFU (wyłączone w [`ca6fbbf30545`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/ca6fbbf305455379488b9a9fdbfc3e6963a88f02)), [`ea6a4884a2fc`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/ea6a4884a2fcecb27249c662512c6c0cdedd1893) przyjmowanie tylko ofiar wiersza anchor przy DFlash |
| PR | Brak |
| unpolar | **brak**: cache expertów w RAM, a unpolar nie ma expertów |

**Problem.** Expert wypierany z VRAM często wraca po kilku tokenach, a ponowny odczyt z NVMe kosztuje ok. 0,6–1 ms. Port przechowywał wypierane experty w RAM, ale kopiował je synchronicznie. Audyt M17 ([`b3514cabd9eb`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b3514cabd9eb8f3c0bc2ae2fb40f51e719aab203)): „plan_victim_us (27.32 s)” „(99.8% of plan_us)”, wyjaśnione jako „63,590 fills x ~430 us (~4.0 GB/s) blocking the main dispatch thread”.

**Mechanizm.** Arena to przypięta pamięć hosta (`mmap` i `cudaHostRegister`) z expertami zapisanymi bez paddingu O_DIRECT. Od [`88b51b866ab7`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/88b51b866ab7a29d43d74873d585b8f982fa11fc) jest podzielona na warstwy. Od [`2f5207e32ce4`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/2f5207e32ce48e5cea737fb9387d70910fe072cb) działa wyłącznie dla ofiar: do RAM trafia tylko expert wypierany z VRAM. `cache_admit_d2h` rezerwuje slot, wydaje trzy `cudaMemcpyAsync` DtoH na osobnym strumieniu i zapisuje event na slot, bez czekania na hoście. Kopia H2D nadpisująca ten sam slot VRAM czeka na event przez `cudaStreamWaitEvent`, czyli na GPU. Trafienie kopiuje expert z areny i usuwa wpis, więc expert nigdy nie leży w obu poziomach naraz. Slot z niegotowym eventem nie jest użyty ponownie. [`e770204fc8f3`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e770204fc8f3a77fe197bd1058bbd4c00be4a492) przeniósł tworzenie strumienia i eventów na wątek główny, bo tworzenie obiektów CUDA w wątku workera dawało deadlock. Fate ([`91ca6aabb5c2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/91ca6aabb5c24b4bcfaf39b84cd2976c7959e45f)) dzieli sloty RAM między warstwy proporcjonalnie do zmierzonych missów każdej warstwy (zakres 32–256 slotów). Przedtem każda warstwa dostawała równą część bajtów. TinyLFU ([`76ee24da94e7`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/76ee24da94e774bfe77abfffd02891353cdf8abf)) odrzucał ofiarę, jeśli jej częstość była niższa niż częstość ofiary LRU w RAM.

**Efekt.** M50 ([`4c81ffa0f6f5`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/4c81ffa0f6f5baa4ad20117d5124291f16defae4), 7 168 MiB, z O_DIRECT): „TG tok/s p1/p2/p3 = **10.84 / 11.18 / 11.44**”, „472/472 byte-exact parity”. M51 ([`6707f6c45432`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/6707f6c45432308b3e6ef05eb7eb8a47e1dafac6), Fate, 7 800 MiB): „TG p1/p2/p3 = **11.68 / 12.15 / 12.25**”, „hits 36,414 -> 39,413, +8.2%”. Większa arena w M51 utrudnia przypisanie zysku samemu Fate. Fate dla VRAM (M55, [`7ef1696a2860`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/7ef1696a28601db6049dab0c40cb64c886827ee6)): „VRAM slot misses INCREASED 75,485 -> **79,667**”, „MOE_VRAM_FATE as specified is NOT a speedup”. TinyLFU (TASK.md w [`76ee24da94e7`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/76ee24da94e774bfe77abfffd02891353cdf8abf)): „Host hits=37,671” przy „TG=10.336306/11.048424/10.707250” wobec 41 116 trafień przy LRU; „Speed and host-hit targets failed”. Replay offline ([`fcad37459e68`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/fcad37459e6892b8aca5dcddf6b2d738f9e68467)): „retain LRU. No causal policy improved both traces”, przy granicy Belady „+27.5852%” mniej odczytów SSD. M23 ([`6189dc490d89`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/6189dc490d89c774d988ee648c474b606e587c5f)) z wyłączonym cache: „TG tok/s (p1/p2/p3): 7.89 / 8.40 / 9.24 - BEST EVER on this engine” w tamtym czasie, bo page cache sam przechowywał ciepłe experty.

**Koszty i ograniczenia.** Każde wyparcie kosztuje kopię DtoH przez PCIe. Arena zabiera 7–10 GiB RAM z 14 GB cgroup. Kopie wyszły poza krytyczną ścieżkę hosta dopiero po serii zawieszeń (M35–M45). Dwa błędy psuły dane: H2D z areny czytało slot już zwolniony i nadpisany, a przyjęcie z paddingiem nadpisywało sąsiedni slot o 3 072 B. Oba naprawiły [`edbc6b3d245c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/edbc6b3d245cd0b18c70d40b16a36ac4b0069345) i [`3c8b666ae5a2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/3c8b666ae5a23c6a32c9b53d11b1d5557be303a2). Wypełnianie areny ze stagingu ([`bbbd75de01a3`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/bbbd75de01a318e8009c788100b8e67e6dee7520)) przegrało, bo staging był w pamięci write-combined, którą CPU czyta z prędkością ok. 0,85 GB/s. M19 ([`327ea64c07de`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/327ea64c07de5e4accd0cf07d190d9aa00ea0a15)): „2,074 us/fill (0.85 GB/s) from a WC source vs 182-201 us from cacheable sources”.

**Jak przenieść do innych silników.** Dotyczy każdej hierarchii VRAM–RAM–dysk dla wag:
1. Poziomy trzymać rozłączne, żeby nie dublować pamięci.
2. Wyparcie kopiować asynchronicznie z eventem na slot.
3. Nadpisanie slotu porządkować na GPU, a nie na hoście.
4. Obiekty CUDA tworzyć tylko w wątku głównym.
5. Sloty dzielić według zmierzonych missów warstw.
6. Przed strojeniem polityki zrobić replay offline z Belady.
7. Unikać odczytu przez CPU z pamięci write-combined.

**Przydatność dla unpolar.** Brak. Nie ma expertów ani poziomu pamięci, między którym trzeba by przenosić wagi.

### T20. Predykcja routingu do prefetchu z NVMe: PREKICK i conveyor

![T20: Predykcja routingu do prefetchu z NVMe: PREKICK i conveyor](betelgeuse-ai--betelgeuse/t20.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`119f7a015e02`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/119f7a015e0256afd40e8d77762768806e710895) PREKICK w porcie, [`1b35bd1877fc`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/1b35bd1877fc1c76ff21353d769c3360af23b6fa) maskowanie rezydentnych na GPU, [`771f17a8a647`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/771f17a8a6474bf8afd3076bac0acc726279c1c1), [`2b667d84411b`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/2b667d84411b8afe3cbd481656996c2977f20005), [`3779d0ac959e`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/3779d0ac959e26171981f9a3406a45c7edcd200e) i [`d29d787f4183`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/d29d787f41835dbd4a16650eeb7990c5d5ea620b) próby odblokowania przejmowania planu, [`0a3e3a202c65`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/0a3e3a202c6517a37712f06bdb1e4fd9526a2d0a) lookahead z warstwy il do il+1, [`84fe234fec49`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/84fe234fec496afa06cc42ccf5a6c737c817fd84) i [`0ed481b26553`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/0ed481b265531c3bc4286f91ad5f6044ee6ee2c0) zbieranie śladów, [`890a4ca58d42`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/890a4ca58d42e6bc3c29470f1f2fe21801c7b57f) conveyor na CPU, [`92f108b68e48`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/92f108b68e4891afbd21eeaa81f3915063d5a117) macierz-wektor AVX2, [`edbc6b3d245c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/edbc6b3d245cd0b18c70d40b16a36ac4b0069345) i [`3c8b666ae5a2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/3c8b666ae5a23c6a32c9b53d11b1d5557be303a2) poprawki, [`1ed0cd0daf68`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/1ed0cd0daf68945cae48187356a2187e1d05b1a3) conveyor jako kernel w grafie, [`7a2fb32658f9`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/7a2fb32658f965e7705eb14b9f8a4284d738be65) pominięcie inicjalizacji przy dopasowaniu pamięci |
| PR | Brak |
| unpolar | **brak**: predykcja routingu MoE |

**Problem.** Ścieżka krytyczna decode to oczekiwanie na NVMe. Gdyby wiedzieć wcześniej, które experty będą potrzebne, odczyt mógłby ruszyć przed missem.

**Mechanizm.** Projekt sprawdził trzy predyktory.
- **PREKICK:** przed uwagą warstwy il graf liczy logity jej routera na stanie sprzed uwagi i maskuje rezydentne experty. Kernel publikuje top 2–3 do zmapowanej pamięci ze `state = 1`. Wolny wątek doorbell przejmuje plan przez CAS 1→2 i czyta przewidziane experty na osobnym `io_uring` z priorytetem IDLE. Późniejszy miss tej samej warstwy „dołącza” do trwającego odczytu.
- **Lookahead ([`0a3e3a202c65`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/0a3e3a202c6517a37712f06bdb1e4fd9526a2d0a)):** stan warstwy il mnożony przez router warstwy il+1, a pakiet jedzie w doorbellu, który host już odpytuje.
- **Conveyor:** wyuczony adapter niskiego rzędu na stanach przed routerem z kilku warstw i z poprzedniego tokenu, liczony najpierw na CPU (AVX2), potem jako kooperacyjny kernel w grafie. Ślady do treningu zbierał kernel KICK wewnątrz strumienia ([`0ed481b26553`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/0ed481b265531c3bc4286f91ad5f6044ee6ee2c0)). Wcześniejsze odczyty tensorów po wykonaniu grafu trafiały na pamięć już ponownie użytą przez ggml-alloc.

**Efekt.** PREKICK, M50 ([`4c81ffa0f6f5`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/4c81ffa0f6f5baa4ad20117d5124291f16defae4)): „[prekick] overlap=55.95% matched=30287 compared=54136 submitted=2”. M52 ([`accaf287b3be`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/accaf287b3bed10d4ecee89614bcf6e4d35cec9e)): „pk_submitted = **1** (M50: 2) - the conditional-KICK-clear fix did NOT unlock host claiming”. Lookahead, M57 ([`fb2a474d8cd2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/fb2a474d8cd2452f2a6c2016d196189e4a024ed5)): „Cross-layer overlap measured = **41.03%**”, „pk_submitted = **3**”, „Performance REGRESSED ~5-8% TG”. Conveyor offline ([`56e57774317c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/56e57774317cf6ca7046dde79e12ab8537b80e33)): „dl=1: R@10 0.699”. Na żywo, M68 ([`25220a622b7c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/25220a622b7c3e7ca5e5a21742f2b7c4315638ba)): „TG tok/s: p1 4.88 / p2 5.32 / p3 5.09 (M61: 11.85 / 12.47 / 12.77) - 2.4x SLOWER”, „joined only ~98 of 5,391 conveyor reads (~1.8% useful)”, „PARITY FAILED”. Wersja w grafie (TASK.md w [`1ed0cd0daf68`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/1ed0cd0daf68945cae48187356a2187e1d05b1a3)): „mean=105.243138861 us ... <15 us remains FAILED”. Jedyna sesja na żywo w [`7a2fb32658f9`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/7a2fb32658f965e7705eb14b9f8a4284d738be65) skończyła się „Result=oom-kill”.

**Koszty i ograniczenia.** Dokumenty zmieniały wyjaśnienie, dlaczego PREKICK prawie nie wysyła odczytów: tempo pętli, czyszczenie stanu przez KICK, widoczność pamięci, rezydencja. Wyjaśnienia o widoczności i rezydencji są ze sobą sprzeczne i żaden dokument ich nie godzi. Conveyor ujawnił dwa błędy korupcji w victim cache ([T19. Victim cache expertów w RAM: wyłączny DtoH i podział Fate](#t19-victim-cache-expertów-w-ram-wyłączny-dtoh-i-podział-fate)). Ewaluacja conveyora strumieniowała macierze routerów z RAM: „~3 GB/ubatch + CPU (~120 ms/token delta)” według M68.

**Jak przenieść do innych silników.** Najważniejsza lekcja dotyczy warunków. Predykcja dla tej samej warstwy daje okno setek mikrosekund, za krótkie na odczyt z NVMe, który trwa ok. 1 ms. Predykcja musi też trafić w expert, którego nie ma już w żadnym cache. Ten sam pomysł zadziałał w silniku Inkling ([T3. Wyuczony CPU routing oracle do prefetchu expertów](#t3-wyuczony-cpu-routing-oracle-do-prefetchu-expertów)), gdzie okno ma 7 ms, transfer idzie przez PCIe w ok. 0,2 ms, a predyktor siedzi w L3 CPU. Przed budową predyktora trzeba zmierzyć długość okna, czas transferu i odsetek missów, które jeszcze nie są w niższym cache.

**Przydatność dla unpolar.** Brak. Nie ma routingu expertów.

### T21. Kontrola page cache w cgroup: bez prefaultu i zrzut mapowań

![T21: Kontrola page cache w cgroup: bez prefaultu i zrzut mapowań](betelgeuse-ai--betelgeuse/t21.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`72ad60c583d6`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/72ad60c583d6c76b0907fad65a2e4947cf343949) zrzut stron expertów tylko na żądanie (`MOE_DROP_MMAP`), [`a1f484ca5fef`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/a1f484ca5fef3422d75392da31591f4e27765f89) `init_mappings(false)` bez prefaultu (commit opisany jako docs), [`0f6d213d30d2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/0f6d213d30d27cf9f72f923ecf4dfaace8e08564) zrzut tylko mapowania PLE, [`8a997317c7e1`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/8a997317c7e1bdec3baf1a82b74b2c941ae0ac12) zwolnienie stron przed alokacją areny, [`74423d5d847e`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/74423d5d847e9301b5310bc7c4b3490251e78806) zachowanie stron `token_embd`, [`79c7c9468925`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/79c7c946892550d97cc3f03dbe8983fda21575d7) pomiar M88 |
| PR | Brak |
| unpolar | **brak**: dotyczy `MAP_POPULATE` i cgroup na Linuksie; na iOS czyste strony mapowanego pliku nie wchodzą do footprintu |

**Problem.** Proces działa w cgroup z `MemoryHigh=13824M` i `MemoryMax=14G`, bez swapu. M11 ([`a3bb0768bdb0`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/a3bb0768bdb0f5fe379d329b01263a19e6ee946d)): „MemoryPeak = ... 13,826-13,830 MiB - OVER MemoryHigh ... memory.events.high=73,840”.

**Mechanizm.** Loader llama.cpp na Linuksie mapuje plik z `MAP_POPULATE`, gdy prefetch jest włączony. M12 ([`a1f484ca5fef`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/a1f484ca5fef3422d75392da31591f4e27765f89)) ustalił, że mapowanie shardu wag z prefetchem wczytywało przy starcie dziesiątki GB do pamięci liczonej przez cgroup. Zmiana `ml.init_mappings(true, ...)` na `ml.init_mappings(false, ...)` zostawia strony do leniwego dociągania. [`0f6d213d30d2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/0f6d213d30d27cf9f72f923ecf4dfaace8e08564) zwalnia przy ładowaniu tylko mapowanie z tablicą PLE (shard 28,8 GB, czytany wierszami na hoście), a resztę page cache zostawia. [`8a997317c7e1`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/8a997317c7e1bdec3baf1a82b74b2c941ae0ac12) przenosi zwalnianie stron przed rejestrację areny Fate. Przy `MOE_DEMAND_DIRECT=1` zwalnia wszystko, bo odczyty i tak omijają page cache. `madvise(MADV_DONTNEED)` idzie per fragment mapowania, a `POSIX_FADV_DONTNEED` per deskryptor. [`74423d5d847e`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/74423d5d847e9301b5310bc7c4b3490251e78806) wyłącza z tego zakres `token_embd`, który staging embeddingu nadal czyta z hosta.

**Efekt.** TASK.md M12 w [`a1f484ca5fef`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/a1f484ca5fef3422d75392da31591f4e27765f89): „`MAP_POPULATE` on the lazy=64-GB shard-2 mmap, prefaulting ~77 GB into the cgroup at load”, „Peak went from 13,826 MiB (M11) to 12,279 MiB”, „PP (prompt) nearly doubled vs M11 ...: 4.64 -> 7.04 (p1), 4.35 -> 6.64 (p2), 5.98 -> 8.90 (p3) tok/s. TG roughly steady 5.9-6.05 tok/s”. M14 ([`50ddacc8c797`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/50ddacc8c797b7e7f2804255f831a3f4e5177c36)): „drops ONLY the PLE shard mapping (27,466 MiB released at load)”, a przy arenie 5 120 MiB „events.high == 0”. M88 ([`79c7c9468925`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/79c7c946892550d97cc3f03dbe8983fda21575d7)): „Real-load cgroup current fell 7034.676 -> 976.695 MiB (-6057.980)”, „MOE_CACHE_MIB=9200 registered 9,646,131,200 B and 5776 slots ... up 376 slots”, ale TG „12.346846/12.833249/12.874792” wobec 12,91/13,36/13,66 w M80.

**Koszty i ograniczenia.** Większa arena z odzyskanej pamięci nie podniosła TG. Zbyt szerokie zwalnianie w M88 wyrzuciło aktywne strony embeddingu, co poprawił [`74423d5d847e`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/74423d5d847e9301b5310bc7c4b3490251e78806). M89 ([`192203add258`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/192203add2582805e9ca663576cc763b19e80863)) miał zapaść na jednym prompcie, której przyczyny logi nie ustaliły.

**Jak przenieść do innych silników.** Dotyczy silników z mmap działających w kontenerze z limitem pamięci. Na Linuksie prefetch przez `MAP_POPULATE` dla pliku większego niż limit cgroup powoduje dławienie przez cały czas pracy. Przy takim pliku mapowanie trzeba robić bez prefaultu, a zwalniać tylko mapowania, które naprawdę są zimne. Zwalnianie musi omijać zakresy, które host nadal czyta.

**Przydatność dla unpolar.** Brak. `MAP_POPULATE` istnieje tylko na Linuksie i llama.cpp używa go pod `#ifdef __linux__`. Na Apple wywołuje `POSIX_MADV_WILLNEED`. W budżecie iOS mapowane wagi zajmują 1,0 MB, bo czyste strony pliku nie wchodzą do `phys_footprint`.

## Ślepe zaułki i regresje

**Rekord 48,3 tok/s silnika Strata był artefaktem.** Przez kilka commitów Betelgeuse gonił wynik Strata, który był o 11 tok/s szybszy. Replay tych samych tras dał w Bel 47,8 tok/s ([`5080bc35ab61`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/5080bc35ab6190f3abc940bd84b1b838041ce822)), co dowiodło równoważności cache. Ledger w [`b42be84b909c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b42be84b909c3b8d9f354aad52a4c2d453a816aa) przypisał różnicę kolejności alokacji, a [`39c6ca980372`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/39c6ca9803727fc57f0dde70f85dddef1bb85bc3) znalazł prawdziwą przyczynę: „`load()` calls `expert_memory()` before the layer loop populates `E.expert_parts`, leaving the 8.19 GiB pinned arena zero-initialized” oraz „All five Strata `final3-*-strata.log` decode outputs are degenerate loops”. Ten sam ledger dodał: „**Invalidation notice**: All Strata GPU-fetch performance numbers recorded above from `feat-latest` are invalid”. Wcześniej [`f88156d77d15`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/f88156d77d15752996c8ae2592ab36206a2fc728) unieważnił archiwalny prompt 16K: „The archived 16K synthetic word-salad prompt ... is **invalid for real-world performance comparisons**”. Lekcja: przy MoE ze stronicowaniem tekst zapętlony w kilku expertach wygląda na szybki. Wynik trzeba sprawdzać hashem lub jakością wyjścia i mierzyć na spójnych promptach.

**Fused GQA wycofany przez pomyłkę.** W dochodzeniu nad rozbieżnością logitów [`e1e2119f884b`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e1e2119f884b2d03c8785101b2925380b613e77e) podmienił kernel na wersję Strata. [`1ad27f03bcbb`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/1ad27f03bcbb2cfc036bfbd2b7abd7f719dc667a) go przywrócił: „It was a diagnostic mistake to replace it with Strata's per-head kernel”.

**Ścieżki rezydencji bez zysku.** Twarda podłoga 1 536 slotów rdzenia dawała +0,18 tok/s przy −41% prefill ([`970dae908bb2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/970dae908bb2f2e63f0ae010cb44ed132c7749db)). Przypięta pula 512 MiB dla CPU ([`e1538e9954a1`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e1538e9954a191d352cae0697b5908b0e477c913)) dała „27.26 tok/s” wobec „27.94” bez niej, a w [`5080bc35ab61`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/5080bc35ab6190f3abc940bd84b1b838041ce822) zyskała jeszcze błąd czasu życia, poprawiony dopiero w [`dc2c2bc839d5`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/dc2c2bc839d53f1df761e48bec4eb11ef1b48649). Ocenianie kandydatów przy uzupełnianiu puli ([`87553e0a004a`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/87553e0a004ab3b3d8d40e2f7b58b769171f9ac5)) i pierwsza wersja GPU fetch z rejestracją aliasów mmap ([`e87c41b13c9c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e87c41b13c9c0abe8bf0f47b6746f56158417a0a), [`e81be4c45d6b`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e81be4c45d6b047a638fd432e2d6dba603387f6d)) zostały zastąpione.

**Spekulacja na silniku ze stronicowaniem.** Każdy wariant DSpark poza drafterem low-bit przegrał ze zwykłym decode z oracle ([T14. DSpark z dokładną weryfikacją wsadową i drafterem low-bit](#t14-dspark-z-dokładną-weryfikacją-wsadową-i-drafterem-low-bit)). Weryfikację singletonów na CPU odrzucono po pomiarze w [`48b6c150a001`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/48b6c150a00127ff4b7f009f65b5861285ea50dd).

**Silnik GGUF: szereg prób odrzuconych na podstawie parity bajtowej albo pomiaru.**
- Profil slotów Arrival-Slack ([`72ad60c583d6`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/72ad60c583d6c76b0907fad65a2e4947cf343949)) psuł zgodność bajtową: „p1 and p3 diverge at the same byte 135”. [`f87719d50182`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/f87719d501825dde8590a4776d1f4eb6b51baeb2) go wyłączył, bo zmiana liczby slotów zmienia kolejność redukcji split-K.
- Prefill z jednym rozwiązaniem tras na ubatch ([`2a3f631416d1`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/2a3f631416d13dec07d51f5e9d38f95ab34cfece)) cofnięto w [`8eda1f8fbba8`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/8eda1f8fbba88ed745effbb76e67be7dfd1990ca): „TG tok/s (p1/p2/p3): 7.04 / 7.14 / 6.95 (M23: 7.89 / 8.40 / 9.24) - REGRESSED 12-33%”.
- Strumieniowanie zimnych expertów w szerokim prefill ([`6ee9bf28f60d`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/6ee9bf28f60d90b5df5fc28caf86809d6a9a8584)) najpierw dawało NaN z niewyzerowanego paddingu ([`0b2711f8bef9`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/0b2711f8bef94ea3fd1840060ed85b3177d0d54f)). Po poprawkach ([`c593ce9ed063`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/c593ce9ed0632508e672e38a265637b9df9b3c24)) M82 ([`145a2c5f5fc7`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/145a2c5f5fc78b629551ed5aaed54ae3d2439313)) podał „quality/determinism FAIL”, więc [`1f55fb81c0e0`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/1f55fb81c0e05b1bbeeeea9383ac6e7c52f549e4) zostawił je jako opcję.
- Busy-poll: dwie próby blokującego czekania kończyły się deadlockiem i zostały cofnięte ([`cc25c643beb1`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/cc25c643beb1a4eb010f993952be26cd6b8bde0b), [`35bd4eccc9bd`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/35bd4eccc9bd95ed4938581abbfa88a5675e10e0)); uśpienie z backoffem cofnięto w [`e4a738930f45`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e4a738930f45f4da7111a00104b1d68c279f3130).
- Victim cache: wypełnianie ze stagingu ([`bbbd75de01a3`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/bbbd75de01a318e8009c788100b8e67e6dee7520), [`7004670dd457`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/7004670dd457c9537b2af443bc85d8cf33ba89fc), [`5608789a894a`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/5608789a894ae8e332a97b0656d4526bd663f3bb)) trafiło na pułapkę pamięci write-combined. Fate dla VRAM ([`88043afcd02c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/88043afcd02c57224cb69337ee2aebd7495239ee)) zwiększył missy. Przypinanie trafień w RAM ([`3ce04ac2a041`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/3ce04ac2a041f1efdbc647b2ac66d878a62a9917)) zagłodziło nowe przyjęcia i [`6115494e4cc3`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/6115494e4cc3144620da6fa1759a80cf17f1357c) je cofnął. TinyLFU przegrał z LRU ([`ca6fbbf30545`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/ca6fbbf305455379488b9a9fdbfc3e6963a88f02)).
- Wstępne ładowanie gorących expertów przy starcie (M24, [`820f70d5654d`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/820f70d5654df5338eee35b713aae11e34060c96)): „seeding did NOT move residency cover”.
- Nakładanie projekcji GDN na dwa strumienie ([`8a997317c7e1`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/8a997317c7e1bdec3baf1a82b74b2c941ae0ac12)): „No isolated GDN kernel savings or end-to-end speedup established” ([`79c7c9468925`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/79c7c946892550d97cc3f03dbe8983fda21575d7)). [`74423d5d847e`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/74423d5d847e9301b5310bc7c4b3490251e78806) wyłączył je domyślnie.
- Łączenie odczytów bez kopii (zero-copy, [`746ac6621534`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/746ac662153453d253d7fed809237c56026bd06c)) dawało zdegenerowane wyjście „333...” i zostało wycofane.

**Błąd w dokumentacji.** Dokumenty M27–M29 twierdziły, że odczyty na żądanie idą przez O_DIRECT. Liczniki deskryptorów w M31–M32 pokazały, że szły przez buforowany deskryptor ([T18. Ścieżka odczytu NVMe: pack 4 KiB, O_DIRECT i sortowanie po offsecie](#t18-ścieżka-odczytu-nvme-pack-4-kib-o_direct-i-sortowanie-po-offsecie)). Lekcja: twierdzenie o ścieżce I/O trzeba sprawdzić licznikiem, a nie lekturą kodu.

## Lekcje dla innych silników

1. **Plan rezydencji według użyć na token** ([T1. Rdzeń pętli rekurencyjnej przypięty w VRAM i plan rezydencji expertów](#t1-rdzeń-pętli-rekurencyjnej-przypięty-w-vram-i-plan-rezydencji-expertów)). Dotyczy lokalnych silników GPU z offloadem MoE i modeli z warstwami powtarzanymi lub współdzielonymi. Warunek: znana struktura wywołań. Zysk: 20,1 → 36,3 tok/s.
2. **Prefetch tylko w oknach, w których łącze stoi, z predyktorem w L3 CPU** ([T3. Wyuczony CPU routing oracle do prefetchu expertów](#t3-wyuczony-cpu-routing-oracle-do-prefetchu-expertów), przeciwny przykład w [T20. Predykcja routingu do prefetchu z NVMe: PREKICK i conveyor](#t20-predykcja-routingu-do-prefetchu-z-nvme-prekick-i-conveyor)). Dotyczy silników ze stronicowaniem wag przez PCIe lub z dysku. Warunek: okno dłuższe niż predykcja plus transfer, prefetch na niskim priorytecie i odrzucanie spóźnionych planów.
3. **Decyzje zależne od danych jako dane na GPU** ([T7. Cały token w jednym CUDA graph z argmaxem na GPU](#t7-cały-token-w-jednym-cuda-graph-z-argmaxem-na-gpu), [T17. Stronicowanie expertów GGUF z NVMe przez doorbell na GPU](#t17-stronicowanie-expertów-gguf-z-nvme-przez-doorbell-na-gpu)). Dotyczy silników z dynamicznym MoE i CUDA graphs. Dzięki temu cały token to jeden graf, a miss nie dzieli grafu.
4. **Kernele decode liczone od liczby SM i bez stagingu małego wejścia** ([T6. Kernele GEMV decode bez shared memory, dopasowane do 28 SM](#t6-kernele-gemv-decode-bez-shared-memory-dopasowane-do-28-sm)). Dotyczy silników GPU na kartach konsumenckich, gdzie domyślne strojenie pochodzi z dużych kart.
5. **Mierzyć krotność użycia zimnych wag przed wdrożeniem spekulacji** ([T14. DSpark z dokładną weryfikacją wsadową i drafterem low-bit](#t14-dspark-z-dokładną-weryfikacją-wsadową-i-drafterem-low-bit)). Dotyczy silników ze stronicowaniem: w batchu weryfikacji zimne experty to głównie singletony.
6. **Hierarchia VRAM–RAM–dysk: poziomy rozłączne, kopie asynchroniczne, replay z Belady przed strojeniem polityki** ([T19. Victim cache expertów w RAM: wyłączny DtoH i podział Fate](#t19-victim-cache-expertów-w-ram-wyłączny-dtoh-i-podział-fate), [T4. Decayed-LFU eviction i podział pul NVFP4 i MXFP8](#t4-decayed-lfu-eviction-i-podział-pul-nvfp4-i-mxfp8)). Dotyczy wszystkich silników z cache wag.
7. **Na Linuksie mapowanie bez `MAP_POPULATE` i O_DIRECT dla zbioru roboczego większego niż page cache** ([T21. Kontrola page cache w cgroup: bez prefaultu i zrzut mapowań](#t21-kontrola-page-cache-w-cgroup-bez-prefaultu-i-zrzut-mapowań), [T18. Ścieżka odczytu NVMe: pack 4 KiB, O_DIRECT i sortowanie po offsecie](#t18-ścieżka-odczytu-nvme-pack-4-kib-o_direct-i-sortowanie-po-offsecie)). Dotyczy serwerów i kontenerów z limitem pamięci.
8. **Sprawdzać jakość wyjścia razem z szybkością** (ślepe zaułki). Dotyczy każdego benchmarku MoE: tekst zdegenerowany trafia w mniej expertów i wygląda na szybki.
9. **Rotacja Hadamarda przed kwantyzacją KV** ([T13. Kwantyzowany KV cache i8r i K8V4 z rotacją Hadamarda](#t13-kwantyzowany-kv-cache-i8r-i-k8v4-z-rotacją-hadamarda)). Dotyczy silników, które chcą 4-bitowego V. Warunek: dryf trzeba zmierzyć, bo Betelgeuse go nie publikuje.

## Metodologia i ograniczenia

- Historia główna (`git log --first-parent`) do HEAD `163208c240f3`. Jednostką jest commit; jedyne merge to scalenie gałęzi `feat/inkling-native-mla` ([`ea3d467db9ff`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/ea3d467db9ffdaa693e15a1694a7e9b5f01a2658), dziewięć commitów gałęzi przeczytanych osobno) i PR #16 (tylko CI).
- **Zakres:** 241 własnych commitów od 2026-11-14 ([`119f7a015e02`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/119f7a015e0256afd40e8d77762768806e710895)). Odziedziczone 12 357 commitów llama.cpp do [`b1b770d90d94`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b1b770d90d94cad9e9ea5b993bdbc383a522fb28) (v1.0.0, 2026-11-13) nie są tu analizowane, bo llama.cpp (`ggml-org/llama.cpp`) ma osobną pozycję w kolejce analiz. Betelgeuse nie scalał później zmian z upstreamu. Przez to raport nie obejmuje optymalizacji llama.cpp, na których Betelgeuse stoi (np. FlashAttention CUDA, CUDA graphs ggml).
- Pominięte automatycznie: 104 commity zmieniające tylko docs, CI lub testy. Spośród nich 78 commitów z wynikami misji przeczytano dla pomiarów, a jeden ([`a14a771b7ae7`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/a14a771b7ae7c6e0de1c0369c8e919f8a73ca19f), flagi buildu release) dodano do kandydatów. Pozostałe 137 przejrzano po opisie i katalogach. Dwa commity opisane jako docs zmieniają kod ([`a1f484ca5fef`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/a1f484ca5fef3422d75392da31591f4e27765f89), [`1c772de85e81`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/1c772de85e816a1f46d87e1270e8e496dc28f0f1)) i są w tabeli.
- Przeczytane w całości (diff i towarzyszące pliki z pomiarami): 97 z 97 kandydatów. Odczyt podzielono na pięć obszarów: pager NVMe, cache i predyktory, rezydencja Inkling, kernele, oracle i spekulacja z MLA. Liczby w raporcie to cytaty z commitów i plików, które te commity dodały (`TASK.md`, `docs/OPTIMISATION-MASTER.md`, `RESULTS.md`, `REPORT.md`).
- Silnik Inkling pochodzi ze Strata PR #6520 (commit źródłowy `d3431b17`, nie w tym repozytorium). Kernele, które przyszły z importem, są opisane jako kod Strata. Pomiary z komentarzy Strata dotyczą innego sprzętu (RTX 3090, Cascade Lake, Zen 3) i tak są oznaczone.
- Wszystkie pomiary projektu pochodzą z jednej maszyny (RTX 3060 12 GB, i5-12400, 16 GB jednokanałowej DDR4, NVMe PCIe 3.0), często z pojedynczych przebiegów. Projekt sam unieważnił część liczb (prompt word-salad, wyniki Strata). Autor analizy nie powtarzał żadnego pomiaru.
- Klon w trybie blobless wymagał wyłączenia wykrywania zmian nazw (`diff.renames=false`) w lokalnym klonie, żeby triage nie pobierał zawartości plików z sieci. Nie zmienia to listy commitów ani plików.

## Wszystkie commity związane z wydajnością

| Data | Commit | Kategoria | Opis (z commita) | Technika |
| --- | --- | --- | --- | --- |
| 2026-11-14 | [`119f7a015e02`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/119f7a015e0256afd40e8d77762768806e710895) | `memory` | moe: port fluxaeros demand-paged MoE engine onto llama.cpp v1.0.0 | T17 |
| 2026-11-14 | [`061ee24dcfb0`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/061ee24dcfb0efdd46a89ac9f25cf7deca546f8c) | `memory` | moe: keep inp-)tokens leaf alive in staged-embedding path | T17 |
| 2026-11-14 | [`0703ea4be294`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/0703ea4be2947b9926c77f15858591542865cef8) | `memory` | moe : multi-shard GGUF O_DIRECT expert pager (port of 9f112749f) | T17 |
| 2026-11-14 | [`d7d60603142d`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/d7d60603142db40370e3f2a06950934d2f9d7301) | `memory` | moe : doorbell demand reader uses slice shard fd (multi-shard) | T17 |
| 2026-11-14 | [`59bb9252c113`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/59bb9252c113a8b85c041cf601e192cc34c369b4) | `memory` | moe : enable Tier-1 host victim cache for multi-shard GGUF pager | T19 |
| 2026-11-14 | [`4a5c176f2abf`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/4a5c176f2abf3928fe6b9a9ecea8ece4d4b5962d) | `memory` | moe : fix victim-cache fill for non-pack GGUF slices | T19 |
| 2026-11-14 | [`e6f60e689ce7`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e6f60e689ce7994fdb686a30de974fda99a8f607) | `memory` | moe : victim-cache fill must copy exact role bytes, not rounded slices | T19 |
| 2026-11-14 | [`2588e2f67cf7`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/2588e2f67cf75b7f78d28864acb565d13961bbba) | `memory` | moe : fix victim-cache arena correctness for mixed-quant layers | T19 |
| 2026-11-14 | [`88b51b866ab7`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/88b51b866ab7a29d43d74873d585b8f982fa11fc) | `memory` | moe : 4 KiB-aligned native-experts pack (v4) + per-layer victim arena | T18, T19 |
| 2026-11-15 | [`1b35bd1877fc`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/1b35bd1877fc1c76ff21353d769c3360af23b6fa) | `memory` | moe: mission 10 direct-gguf offset-sorted stage_ev pipeline + non-pack prekick (Rule A+B) | T18, T20 |
| 2026-11-15 | [`09978b2b4fe0`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/09978b2b4fe008ef74a69f03997c199df941ea03) | `memory` | moe: mission 11 role-grouped coalesced O_DIRECT prefill reads | T18 |
| 2026-11-15 | [`746ac6621534`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/746ac662153453d253d7fed809237c56026bd06c) | `memory` | moe: mission 11 fixes - 512-aligned spans, zero-copy reverted, static buffers | T18 |
| 2026-11-15 | [`72ad60c583d6`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/72ad60c583d6c76b0907fad65a2e4947cf343949) | `memory` | moe: mission 12 arrival-slack slots (192/74/46 = 4002) + page-cache retention by default | T21 |
| 2026-11-15 | [`a1f484ca5fef`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/a1f484ca5fef3422d75392da31591f4e27765f89) | `memory` | docs: mission 12 results; prefault removal root-caused the 72k throttles | T21 |
| 2026-11-15 | [`f87719d50182`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/f87719d501825dde8590a4776d1f4eb6b51baeb2) | `memory` | moe: mission 13 gate Arrival-Slack behind MOE_ARRIVAL_SLACK=1 | — |
| 2026-11-15 | [`0f6d213d30d2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/0f6d213d30d27cf9f72f923ecf4dfaace8e08564) | `memory` | moe: drop only the PLE shard mapping (bounded file footprint) | T21 |
| 2026-11-15 | [`ff4cdedb5b5a`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/ff4cdedb5b5a0d98b491b4682699fdaa0a67af43) | `tooling` | moe: mission 15 MOE_PROF=1 lightweight phase instrumentation | — |
| 2026-11-15 | [`b6e87c585b4e`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b6e87c585b4e9bb6730c198dab1ee04fecf3bdc0) | `cpu-overhead` | moe: mission 16 - strip hot-loop fences/allocs; sub-phase plan profiling | T17 |
| 2026-11-15 | [`1c772de85e81`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/1c772de85e816a1f46d87e1270e8e496dc28f0f1) | `memory` | docs: mission 16 results - plan_us isolated to victim dtoh fill (99.8%) | T19 |
| 2026-11-15 | [`bbbd75de01a3`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/bbbd75de01a318e8009c788100b8e67e6dee7520) | `memory` | moe: mission 18 - fill victim cache from stage_host, drop DtoH back-fill | T19 |
| 2026-11-15 | [`7004670dd457`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/7004670dd457c9537b2af443bc85d8cf33ba89fc) | `memory` | Revert "moe: mission 18 - fill victim cache from stage_host, drop DtoH back-fill" | T19 |
| 2026-11-15 | [`5608789a894a`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/5608789a894ae8e332a97b0656d4526bd663f3bb) | `memory` | Reapply "moe: mission 18 - fill victim cache from stage_host, drop DtoH back-fill" | T19 |
| 2026-11-15 | [`627571fdc886`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/627571fdc886db26f54a17d9588683525daf8512) | `memory` | moe: mission 20 - reapply stage-to-arena fill with WC off by default | T19 |
| 2026-11-15 | [`2a3f631416d1`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/2a3f631416d13dec07d51f5e9d38f95ab34cfece) | `batching-scheduling` | moe: mission 25 - expert-chunked single-resolve PP for n_tokens ) 6 | — |
| 2026-11-15 | [`8eda1f8fbba8`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/8eda1f8fbba88ed745effbb76e67be7dfd1990ca) | `batching-scheduling` | Revert "moe: mission 25 - expert-chunked single-resolve PP for n_tokens ) 6" | — |
| 2026-11-15 | [`0f3331c369fc`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/0f3331c369fcdf7ad9bf28f4cf6b1110174706ec) | `tooling` | moe: mission 26 - M23 restored (revert) + zero-sync nvme_us CQE histogram | T18 |
| 2026-11-15 | [`3db5c05a3b72`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/3db5c05a3b722de43bdfb5700892af32fa360a10) | `cpu-overhead` | moe: mission 28 - kill 119M-iteration EAGAIN busy-poll in CQE reap | T17 |
| 2026-11-15 | [`cc25c643beb1`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/cc25c643beb1a4eb010f993952be26cd6b8bde0b) | `cpu-overhead` | Revert "moe: mission 28 - kill 119M-iteration EAGAIN busy-poll in CQE reap" | T17 |
| 2026-11-15 | [`1609089eda4e`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/1609089eda4e6683543ce3bc423fca7477021ae4) | `cpu-overhead` | moe: mission 28 - poll()-based dual-ring wait, drop EAGAIN busy-poll | T17 |
| 2026-11-15 | [`35bd4eccc9bd`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/35bd4eccc9bd95ed4938581abbfa88a5675e10e0) | `cpu-overhead` | Revert "moe: mission 28 - poll()-based dual-ring wait, drop EAGAIN busy-poll" | T17 |
| 2026-11-15 | [`0bd691f45505`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/0bd691f455059c766b9b782ceca8c1f69f2b8bdc) | `cpu-overhead` | moe: mission 30 - deadlock-free spec_ring_inflight reap loop | T17 |
| 2026-11-15 | [`81329b56ba20`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/81329b56ba2048c334a51445ff25b62d80b6f463) | `memory` | moe: mission 31 - MOE_DEMAND_BUF=1 opt-in + nvme_us 4-bucket split | T18 |
| 2026-11-16 | [`791098f9850a`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/791098f9850a9cbc6ba3471941808a3b7b703afe) | `tooling` | moe: mission 32 - split nvme prep path, rfd fd counters | T18 |
| 2026-11-16 | [`13b69fdde293`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/13b69fdde293a1e89dc9890098241dfba111da2e) | `memory` | moe: mission 33 - MOE_DEMAND_DIRECT=1 O_DIRECT demand fd | T18 |
| 2026-11-16 | [`2f5207e32ce4`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/2f5207e32ce48e5cea737fb9387d70910fe072cb) | `memory` | moe: mission 35 - non-blocking Exclusive DtoH VRAM-)RAM victim cache | T19 |
| 2026-11-16 | [`e770204fc8f3`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e770204fc8f3a77fe197bd1058bbd4c00be4a492) | `memory` | moe: mission 39 - pre-create d2h_stream + all CUDA events on main thread | T19 |
| 2026-11-16 | [`8ae2a189c388`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/8ae2a189c3885195d0cc3334cbdbf6460351760c) | `memory` | moe: mission 45 - auto-promote in_flight cache_fate==2 once DtoH fires | T19 |
| 2026-11-16 | [`e4a738930f45`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e4a738930f45f4da7111a00104b1d68c279f3130) | `cpu-overhead` | moe: mission 50 - doorbell worker back to _mm_pause spin | T17 |
| 2026-11-16 | [`91ca6aabb5c2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/91ca6aabb5c24b4bcfaf39b84cd2976c7959e45f) | `memory` | moe: mission 51 - miss-weighted per-layer host-RAM slot allocation (Fate) | T19 |
| 2026-11-16 | [`771f17a8a647`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/771f17a8a6474bf8afd3076bac0acc726279c1c1) | `memory` | moe: mission 52 - conditional KICK prediction clear (system-scope CAS) | T20 |
| 2026-11-16 | [`2b667d84411b`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/2b667d84411b8afe3cbd481656996c2977f20005) | `memory` | moe: mission 53 - PREKICK diagnostics + hoisted claim sweep | T20 |
| 2026-11-16 | [`3779d0ac959e`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/3779d0ac959e26171981f9a3406a45c7edcd200e) | `memory` | moe: mission 54 - volatile pre-filter for PREKICK claim + diagnostics | T20 |
| 2026-11-16 | [`88043afcd02c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/88043afcd02c57224cb69337ee2aebd7495239ee) | `memory` | moe: mission 55 - VRAM residual-miss Fate slot table | T19 |
| 2026-11-16 | [`b90ba2d2b352`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b90ba2d2b352a865277d741c063e967380b0a911) | `memory` | moe: mission 56 - MOE_VRAM_FATE default off (parity-safe) | T19 |
| 2026-11-16 | [`0a3e3a202c65`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/0a3e3a202c6517a37712f06bdb1e4fd9526a2d0a) | `memory` | moe: mission 57 - dbs-piggybacked il-)il+1 lookahead (MOE_ORACLE_DBS=1) | T20 |
| 2026-11-16 | [`d29d787f4183`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/d29d787f41835dbd4a16650eeb7990c5d5ea620b) | `memory` | moe: mission 60 - same-layer PREKICK via dbs pred_state (MOE_PREKICK path) | T20 |
| 2026-11-16 | [`739f7bc00d4e`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/739f7bc00d4e789b936593eafab94b02f4244e00) | `memory` | moe: mission 61 - skip redundant DtoH when VRAM eviction expert already in Fate RAM | T19 |
| 2026-11-16 | [`3ce04ac2a041`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/3ce04ac2a041f1efdbc647b2ac66d878a62a9917) | `memory` | moe: mission 62 - skip cache_remove on Fate RAM hits; split [moe_prof] into PP/TG | T19 |
| 2026-11-16 | [`6115494e4cc3`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/6115494e4cc3144620da6fa1759a80cf17f1357c) | `memory` | moe: mission 63 - restore cache_remove on Fate RAM hits (M61) | T19 |
| 2026-11-16 | [`84fe234fec49`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/84fe234fec496afa06cc42ccf5a6c737c817fd84) | `tooling` | moe: mission 64 - MOE_ORACLE_TRACE binary collector | T20 |
| 2026-11-17 | [`0ed481b26553`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/0ed481b265531c3bc4286f91ad5f6044ee6ee2c0) | `tooling` | moe: mission 67 - in-stream KICK trace capture | T20 |
| 2026-11-17 | [`890a4ca58d42`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/890a4ca58d42e6bc3c29470f1f2fe21801c7b57f) | `memory` | moe: mission 68 - rolling conveyor prefetch (dl=1,2) with multi-slot spec | T20 |
| 2026-11-17 | [`92f108b68e48`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/92f108b68e4891afbd21eeaa81f3915063d5a117) | `kernels` | moe: mission 68 - route conveyor h-projection through AVX2 matvec | T20 |
| 2026-11-17 | [`edbc6b3d245c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/edbc6b3d245cd0b18c70d40b16a36ac4b0069345) | `memory` | moe: mission 68 - fix Fate-arena H2D race, fuse conveyor gate sweep, fence Mission 57 | T19, T20 |
| 2026-11-17 | [`3c8b666ae5a2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/3c8b666ae5a23c6a32c9b53d11b1d5557be303a2) | `memory` | moe : protect Fate DMA sources and correct conveyor joins | T19, T20 |
| 2026-11-17 | [`1ed0cd0daf68`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/1ed0cd0daf68945cae48187356a2187e1d05b1a3) | `graphs-compilation` | moe : capture the FP16 conveyor predictor in the decode graph | T20 |
| 2026-11-17 | [`7a2fb32658f9`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/7a2fb32658f965e7705eb14b9f8a4284d738be65) | `loading-startup` | moe : skip conveyor initialization during memory fitting | T20 |
| 2026-11-20 | [`76ee24da94e7`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/76ee24da94e774bfe77abfffd02891353cdf8abf) | `memory` | moe : add TinyLFU host cache admission | T19 |
| 2026-11-20 | [`ca6fbbf30545`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/ca6fbbf305455379488b9a9fdbfc3e6963a88f02) | `memory` | moe : restore LRU host cache admission by default | T19 |
| 2026-11-20 | [`6ee9bf28f60d`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/6ee9bf28f60d90b5df5fc28caf86809d6a9a8584) | `memory` | moe : stream missing experts in wide prefill | — |
| 2026-11-20 | [`1f55fb81c0e0`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/1f55fb81c0e05b1bbeeeea9383ac6e7c52f549e4) | `memory` | moe : keep expert prefill opt-in after parity failure | — |
| 2026-11-20 | [`0b2711f8bef9`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/0b2711f8bef94ea3fd1840060ed85b3177d0d54f) | `memory` | moe : clear quantized tails after prefill staging | — |
| 2026-11-20 | [`c593ce9ed063`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/c593ce9ed0632508e672e38a265637b9df9b3c24) | `memory` | moe : keep cropped prefill on the transient stage | — |
| 2026-11-20 | [`c96c5a3a27ff`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/c96c5a3a27ffcf663d112c257b5d804908fe2fc6) | `tooling` | moe : trace decode copy dependencies and direct read batches | — |
| 2026-11-20 | [`ea6a4884a2fc`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/ea6a4884a2fcecb27249c662512c6c0cdedd1893) | `memory` | moe : admit only anchor victims during DFlash verification | T19 |
| 2026-11-20 | [`8a997317c7e1`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/8a997317c7e1bdec3baf1a82b74b2c941ae0ac12) | `memory` | moe : reclaim pages before Fate and overlap GDN projections | T21 |
| 2026-11-20 | [`79c7c9468925`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/79c7c946892550d97cc3f03dbe8983fda21575d7) | `tooling` | docs : record M88 benchmark and expose GDN capture counts | T21 |
| 2026-11-21 | [`74423d5d847e`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/74423d5d847e9301b5310bc7c4b3490251e78806) | `memory` | moe : preserve token embeddings during startup reclaim | T21 |
| 2026-11-21 | [`5536451db998`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/5536451db998ac53d2499410f680fb2cd475a78d) | `cpu-overhead` | moe : restore trace scope and keep disabled probes out of the graph | — |
| 2026-11-24 | [`970dae908bb2`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/970dae908bb2f2e63f0ae010cb44ed132c7749db) | `memory` | Inkling-2-Mini Mission 1: Pin Looped Core | T1, T6, T7, T8, T11, T12, T13 |
| 2026-11-24 | [`4d8f73c36163`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/4d8f73c36163a5aa22000b60f17ff28ffe6c2e39) | `speculative-decoding` | Small-batch DSpark verify | T14 |
| 2026-11-24 | [`e1538e9954a1`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e1538e9954a191d352cae0697b5908b0e477c913) | `kv-cache` | server: support Inkling direct K8/V4 and pinned experts | T13 |
| 2026-11-25 | [`87553e0a004a`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/87553e0a004ab3b3d8d40e2f7b58b769171f9ac5) | `memory` | Commit the working phase-aware runtime first. | T9 |
| 2026-11-25 | [`b5365cc34f97`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b5365cc34f974f567fec7f0e6a0d0afe27757290) | `tooling` | then commit the benchmark report, coherent prompt, runner, and supporting results separately. | T9 |
| 2026-11-25 | [`c4ad0e1387d5`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/c4ad0e1387d59c2c259b25c395c0884143ea7e1c) | `memory` | inkling2: preserve phase-aware runtime baseline | T9, T12 |
| 2026-11-25 | [`e87c41b13c9c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e87c41b13c9c0abe8bf0f47b6746f56158417a0a) | `memory` | inkling2: add phase-aware GPU fetch with bounded registration | T2 |
| 2026-11-25 | [`86cda879d53c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/86cda879d53c68cabf5558aab384f7b74f2ab230) | `tooling` | bench: preserve phase-aware residency prompts and raw results | — |
| 2026-11-25 | [`e81be4c45d6b`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e81be4c45d6b047a638fd432e2d6dba603387f6d) | `memory` | inkling2: make GPU fetch selective, multi-layer and MXFP8-capable | T2 |
| 2026-11-25 | [`f88156d77d15`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/f88156d77d15752996c8ae2592ab36206a2fc728) | `memory` | inkling2: use Strata packed GPU fetch after prefill | T2, T1 |
| 2026-11-25 | [`5080bc35ab61`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/5080bc35ab6190f3abc940bd84b1b838041ce822) | `memory` | inkling2: replay Strata routing and suspend fetch on KV shrink | T9 |
| 2026-11-25 | [`e1e2119f884b`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e1e2119f884b2d03c8785101b2925380b613e77e) | `memory` | inkling2: add Strata attention and early-pin diagnostics, record natural task benchmark | T8 |
| 2026-11-25 | [`1ad27f03bcbb`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/1ad27f03bcbb2cfc036bfbd2b7abd7f719dc667a) | `attention` | inkling2: restore fused GQA, mitigate KV shrink graph replay, record four-way check | T8 |
| 2026-11-25 | [`b42be84b909c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b42be84b909c3b8d9f354aad52a4c2d453a816aa) | `kv-cache` | inkling2: fix KV shrink fetch rebuild and record prefill logit root cause | T9 |
| 2026-11-26 | [`39c6ca980372`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/39c6ca9803727fc57f0dde70f85dddef1bb85bc3) | `memory` | ink2 : decayed-LFU eviction, overlapped fetch, SM GEMV tuning, GPU argmax | T4, T5, T6, T7 |
| 2026-11-26 | [`5218f01ae59e`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/5218f01ae59e8f1de177c51f31ed46285e97d581) | `kernels` | ink2 : zero-smem ldg BF16/MXFP8 GEMVs, half-warp NVFP4 down, skip core CPU ring | T6, T7 |
| 2026-11-26 | [`b23825de7f7c`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b23825de7f7c0f081d07d6410617ea99fba28904) | `memory` | ink2 : balance evictable pool, tune dLFU cap, prioritize fetch stream | T4, T5, T1 |
| 2026-11-26 | [`e16a2a7f2785`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/e16a2a7f27851bcd0e6b27af3f490fd73b1e60e5) | `kernels` | ink2 : fast greedy serve, u2 NVFP4, K64 gate, slide64 GQA, staged fetch | T6, T8, T5 |
| 2026-11-26 | [`eba5fd4bf826`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/eba5fd4bf826389ee7df4f2c12f4d2cee705fa5a) | `memory` | ink2 : optimize prefill/decode lifecycle and transition in bel-server | T9, T2, T11 |
| 2026-11-26 | [`db1f05d1b5c5`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/db1f05d1b5c5174f38c2739878740a28205f7728) | `kernels` | inkling2 : optimize NVFP4 decode GEMV and host overlap | T6, T7 |
| 2026-11-26 | [`dc2c2bc839d5`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/dc2c2bc839d53f1df761e48bec4eb11ef1b48649) | `kernels` | ink2 : prepare Betelgeuse v0.7.0 alpha-orionis release | T2, T9 |
| 2026-11-27 | [`21816832b3f3`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/21816832b3f3460074deb90502a2445368497fc2) | `memory` | ink2 : evaluate Phase II.2 learned routing oracle feasibility | T3 |
| 2026-11-27 | [`dbf0c069f1f9`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/dbf0c069f1f91012b9a60a54c16f387389b3750e) | `memory` | ink2 : evaluate CPU INT8 vs GPU Small128H and hybrid routing oracles | T3 |
| 2026-11-27 | [`d5c02f87131b`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/d5c02f87131bb071d418ea1db552210f1806e55f) | `memory` | ink2 : scale Phase II.2 routing oracle to 250K with distill+rank and sealed eval | T3 |
| 2026-11-27 | [`b657718360c9`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/b657718360c936fd99b4c443547dbd123d5286da) | `memory` | ink2 : integrate CPU AVX-VNNI predictive routing conveyor | T3 |
| 2026-11-30 | [`ea3d467db9ff`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/ea3d467db9ffdaa693e15a1694a7e9b5f01a2658) | `attention` | Merge branch 'feat/inkling-native-mla' | T14, T16 |
| 2026-11-30 | [`52f285cf02f5`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/52f285cf02f5d5bcbe885a09a5137c567fdda5ed) | `speculative-decoding` | betelgeuse: add Inkling ngram-mod speculation | T15 |
| 2026-11-30 | [`a14a771b7ae7`](https://github.com/Betelgeuse-AI/Betelgeuse/commit/a14a771b7ae7c6e0de1c0369c8e919f8a73ca19f) | `build` | release: pin CUDA 13 performance profile | — |
