# uzu: optymalizacje inference w historii commitów

| | |
| --- | --- |
| Repozytorium | [trymirai/uzu](https://github.com/trymirai/uzu) |
| Kategoria w katalogu | Lokalne inference na CPU i GPU |
| Przeanalizowany HEAD | [`ae8c876aa18b`](https://github.com/trymirai/uzu/commit/ae8c876aa18baf8b2d1d58aa95ef4cdd2b60abce) z 2026-12-10 |
| Historia | 2025-06-23 – 2026-12-10: 1114 commitów w historii głównej (first-parent) |
| Przegląd | 1035 przejrzanych po opisie, 79 pominiętych automatycznie (tylko docs, CI, testy), 373 związanych z wydajnością, 324 przeczytanych w całości |
| Data analizy | 2026-12-11 |

## Najważniejsze wnioski

- uzu w półtora roku przeszło od hybrydy z MPSGraph do wyłącznie własnych kerneli Metal ([T19. Własne kernele Metal zamiast MPSGraph](#t19-własne-kernele-metal-zamiast-mpsgraph)), a mnożenia oparło na jednym szablonie GEMM z prologiem wag, rdzeniem MMA i transformacją wyjścia ([T1. Jeden kernel GEMM: prolog wag, rdzeń MMA i transformacja wyjścia](#t1-jeden-kernel-gemm-prolog-wag-rdzeń-mma-i-transformacja-wyjścia)).
- Na M5 GEMM korzysta z jednostek macierzowych przez Metal Performance Primitives; ładowanie fragmentów prosto z pamięci do rejestrów skróciło GEMM BF16 o ok. 24 do 32% (PR #350, [T2. GEMM na jednostkach macierzowych M5 (MXU) przez Metal Performance Primitives](#t2-gemm-na-jednostkach-macierzowych-m5-mxu-przez-metal-performance-primitives)).
- Grupowany kernel attention z fuzją GQA dla krótkich sufiksów przy długim kontekście jest według PR #879 do 10,9× szybszy (sufiks 15 tokenów, 102k KV, M5 Max, [T6. Grupowany kernel attention z fuzją GQA dla krótkich sufiksów](#t6-grupowany-kernel-attention-z-fuzją-gqa-dla-krótkich-sufiksów)).
- Największy osobny wątek to speculative decoding: drafter DFlash, drzewo Weaver i budowa drzewa na GPU bez przerwy na CPU, gdzie linearyzacja drzewa przyspieszyła 17 do 203× (PR #1086, [T10. Budowa drzewa draftów na GPU bez przerwy na CPU między drafterem a weryfikatorem](#t10-budowa-drzewa-draftów-na-gpu-bez-przerwy-na-cpu-między-drafterem-a-weryfikatorem)); model poleceń Metal 4 dał 12,4 do 18,3% więcej tokenów na sekundę na modelach 27 do 30B (PR #796, [T15. Własne bindingi Metal i model poleceń Metal 4: command buffers, argument tables i residency sets](#t15-własne-bindingi-metal-i-model-poleceń-metal-4-command-buffers-argument-tables-i-residency-sets)).
- Dla unpolar najważniejsze są kernele Gated DeltaNet: postać WY/UT chunked prefillu i przestawienie pętli rekurencji to algorytmy, które można przenieść do opu CPU llama.cpp liczącego 18 z 24 warstw `qwen35` (karta O08, [T5. Chunked prefill Gated DeltaNet w postaci WY/UT na jednostkach macierzowych](#t5-chunked-prefill-gated-deltanet-w-postaci-wyut-na-jednostkach-macierzowych), [T20. Rekurencja Gated DeltaNet ze stanem w rejestrach: prefill token po tokenie i fused krok decode](#t20-rekurencja-gated-deltanet-ze-stanem-w-rejestrach-prefill-token-po-tokenie-i-fused-krok-decode)).
- uzu ma osobny typ modelu pod klasyfikację bez generowania, z readoutem tylko dla kodów odpowiedzi ([T18. Decision models: klasyfikacja w jednym przebiegu z readoutem tylko dla kodów odpowiedzi](#t18-decision-models-klasyfikacja-w-jednym-przebiegu-z-readoutem-tylko-dla-kodów-odpowiedzi)); to obciążenie unpolar, ale uzu liczy wspólny tekst od nowa dla każdego pytania, a unpolar już kopiuje stan elementu.

## Architektura w skrócie

uzu to silnik inference w Rust firmy Mirai (licencja MIT). Rdzeń jest w crate `crates/uzu-engine` (we wcześniejszych commitach `crates/uzu` i `crates/backend-uzu`); CLI, serwer zgodny z API OpenAI, sesje czatu i decyzji oraz bindingi dla Pythona, Swifta i TypeScriptu są w `crates/legacy/*`. Modele przychodzą jako safetensors z własnego eksportera Mirai, z formatami kwantyzacji, których nie ma w GGUF (afiniczne grupy, wagi obrócone transformacją Hadamarda, kody trellis, 2 bity). Silnik uruchamia m.in. Qwen3, Qwen3.5 i Qwen3.6 (hybrydy z warstwami Gated DeltaNet), Gemmę, modele z mikserami ShortConv w stylu LFM2, MoE oraz własne modele Mirai.

Backendy:

- **Metal** (macOS, iOS): główny backend i źródło niemal wszystkich optymalizacji. Każda warstwa modelu to „encodable block” (`encodable_block/*`), który koduje swoje kernele do wspólnego command buffera; nie ma grafu obliczeń w stylu ggml ani kompilatora grafu. Kernele są pisane ręcznie w Metal Shading Language z własnym DSL do specjalizacji przez function constants. Mnożenia mają dwie rodziny ścieżek: jednostki macierzowe M5 i A19 (MXU, przez Metal 4 i Metal Performance Primitives) oraz `simdgroup_matrix` 8 × 8 na starszych układach.
- **Vulkan** (Linux, Windows, Android): od listopada 2026 roku, kernele w Slangu z cooperative matrix tam, gdzie sterownik je ma.
- **CPU**: skalarna implementacja referencyjna, która służy do sprawdzania poprawności kerneli GPU, a nie do szybkiego inference. W całej historii jedynym kodem NEON był `neon_argmax_f32` do samplingu, usunięty w kwietniu 2026.
- **WebGPU**: runtime bez działającej ścieżki obliczeń; po tej próbie zostało narzędzie Slang używane przez Vulkan.

Hot path: prefill to głównie GEMM (rdzeń MMA z prologiem dekwantyzacji wag i transformacją wyjścia) oraz kernele attention i chunked Gated DeltaNet. Decode to GEMV z dekwantyzacją w rejestrach i speculative decoding: od grudnia 2025 z drzewem (trie) budowanym na CPU, a od lipca 2026 z drafterem DFlash, który proponuje bloki tokenów, i Weaverem, który buduje z nich drzewo; model docelowy weryfikuje całe drzewo w jednym przebiegu z maską trie. Pod klasyfikację (bez generowania) uzu ma osobny typ modelu, decision model.

## Przydatność dla unpolar

| Technika | Ocena | Dlaczego |
| --- | --- | --- |
| [T1. Jeden kernel GEMM: prolog wag, rdzeń MMA i transformacja wyjścia](#t1-jeden-kernel-gemm-prolog-wag-rdzeń-mma-i-transformacja-wyjścia) | brak | kernel_mul_mm_q8_0_f32 w llama.cpp b12110 ma na Macu ten sam podział na dekwantyzację kafelka do half i rdzeń simdgroup 8×8, epilogi uzu służą RHT i soft cap, a iOS liczy na CPU |
| [T2. GEMM na jednostkach macierzowych M5 (MXU) przez Metal Performance Primitives](#t2-gemm-na-jednostkach-macierzowych-m5-mxu-przez-metal-performance-primitives) | brak | MXU są tylko w GPU M5 i A19: iOS liczy bez Metalu, a podłogowy MacBook Air M4 ich nie ma; Mac z M5 to przyszła opcja przez ścieżkę tensor API w llama.cpp |
| [T3. Afiniczna kwantyzacja grupowa wag: skala z biasem lub zero-pointem, wariant symetryczny i grupa 16](#t3-afiniczna-kwantyzacja-grupowa-wag-skala-z-biasem-lub-zero-pointem-wariant-symetryczny-i-grupa-16) | brak | unpolar ma tylko Q8_0 (symetryczne 8 bitów, blok 32, skala f16), czyli odpowiednik symetrycznego W8 g32 z uzu; bias, zero-point i grupa 16 służą wagom 4-bitowym, zabronionym przez MODEL-04 |
| [T4. Zunifikowany GEMV dla decode: jedno źródło dla wag pełnej precyzji i kwantyzowanych oraz tablice strojenia](#t4-zunifikowany-gemv-dla-decode-jedno-źródło-dla-wag-pełnej-precyzji-i-kwantyzowanych-oraz-tablice-strojenia) | brak | unpolar nic nie generuje; mat-vec to tylko LM head ostatniej pozycji, który na iPhonie llama.cpp liczy iloczynami int8 Q8_0 na CPU, a GEMV uzu to kernel Metal z kodami zamienianymi na float |
| [T5. Chunked prefill Gated DeltaNet w postaci WY/UT na jednostkach macierzowych](#t5-chunked-prefill-gated-deltanet-w-postaci-wyut-na-jednostkach-macierzowych) | wysoka | Algorytm WY/UT nie zależy od Metalu i może zastąpić szeregową pętlę po tokenach w opie CPU GATED_DELTA_NET llama.cpp (18 z 24 warstw qwen35); uzu mierzy zysk tylko na MXU M5, na CPU A19 trzeba go zmierzyć |
| [T6. Grupowany kernel attention z fuzją GQA dla krótkich sufiksów](#t6-grupowany-kernel-attention-z-fuzją-gqa-dla-krótkich-sufiksów) | częściowa | W b12110 FA czyta K/V osobno dla każdej głowy Q na Metalu i w ścieżce CPU dla pytań poniżej 64 tokenów, ale uzu mierzy zyski grupowania tylko przy decode, weryfikacji i KV od 16k. |
| [T7. Weryfikacja drzewa draftów w jednym przebiegu modelu docelowego](#t7-weryfikacja-drzewa-draftów-w-jednym-przebiegu-modelu-docelowego) | brak | Unpolar niczego nie generuje, więc nie ma drzewa do weryfikacji; prompt bez spekulacji idzie w uzu ścieżką płaską z maską causal, której ta technika nie zmienia. |
| [T8. DFlash: blokowy drafter i obcięcie jego prefillu oraz readoutu](#t8-dflash-blokowy-drafter-i-obcięcie-jego-prefillu-oraz-readoutu) | brak | To drafter speculative decoding, a unpolar niczego nie generuje; koszt prefillu draftu (28 do 12 ms przy 4k w PR 1313) płaci tylko silnik z załadowanym spekulatorem. |
| [T9. Weaver: drzewo draftów z uczonym re-rankingiem, confidence head i kształtami drzewa per urządzenie](#t9-weaver-drzewo-draftów-z-uczonym-re-rankingiem-confidence-head-i-kształtami-drzewa-per-urządzenie) | brak | Weaver buduje i przycina drzewo draftów dla speculative decoding, a unpolar tylko czyta logity kodów opcji na ostatniej pozycji, bez generowania. |
| [T10. Budowa drzewa draftów na GPU bez przerwy na CPU między drafterem a weryfikatorem](#t10-budowa-drzewa-draftów-na-gpu-bez-przerwy-na-cpu-między-drafterem-a-weryfikatorem) | brak | Technika usuwa przerwy CPU między drafterem, budową drzewa i weryfikatorem; unpolar nie ma tych etapów, a na iOS w ogóle nie używa GPU. |
| [T11. Decode łańcuchowany na GPU: kilka przebiegów w locie i token z samplingu podawany bez CPU](#t11-decode-łańcuchowany-na-gpu-kilka-przebiegów-w-locie-i-token-z-samplingu-podawany-bez-cpu) | brak | Technika dotyczy tylko pętli decode, a unpolar niczego nie generuje: na element liczy dwa prefille i raz czyta logity ostatniej pozycji |
| [T12. Randomized Hadamard Transform: incoherence processing z fuzją w normie, embeddingu i epilogu GEMM](#t12-randomized-hadamard-transform-incoherence-processing-z-fuzją-w-normie-embeddingu-i-epilogu-gemm) | brak | RHT niczego nie przyspiesza, tylko poprawia dokładność kwantyzacji, czego nikt nie zmierzył; unpolar ma Q8_0 i aktywacje F32, a obrócone wagi to pochodna modelu spoza MODEL-04 |
| [T13. KV cache w INT8: wiersze obrócone Hadamardem, skale bf16 na wiersz i kafelki pod MMA](#t13-kv-cache-w-int8-wiersze-obrócone-hadamardem-skale-bf16-na-wiersz-i-kafelki-pod-mma) | częściowa | KV ma tylko 6 warstw attention (12,6 MB w F16); format uzu dałby ok. 6,3 MB, tylko 0,34 MB mniej niż Q8_0 z b12110, który na CPU traci kafelkowy FA; do sprawdzenia zostają znaki ±1 przed rotacją |
| [T14. Kwantyzacja aktywacji do int8 (A8W8, A8W4) i iloczyny int8 na MXU](#t14-kwantyzacja-aktywacji-do-int8-a8w8-a8w4-i-iloczyny-int8-na-mxu) | częściowa | kernele i pomiary (1.40x do 2.11x na A19) wymagają MXU GPU M5/A19; przenosi się algorytm karty O07, który ggml-cpu ma już jako Q8_0 x Q8_0, ale na iOS te mnożenia przejmuje BLAS z dekwantyzacją do F32 |
| [T15. Własne bindingi Metal i model poleceń Metal 4: command buffers, argument tables i residency sets](#t15-własne-bindingi-metal-i-model-poleceń-metal-4-command-buffers-argument-tables-i-residency-sets) | brak | llama.cpp b12110 ma już na Metalu bariery tylko przy konflikcie zakresów i residency sets; reszta to przepisanie ggml-metal na Metal 4, a jedyny pomiar to decode modeli 27–30B |
| [T16. Alokator pamięci GPU: pule per command buffer, aliasowanie po czasie życia i śledzenie zależności zakresów](#t16-alokator-pamięci-gpu-pule-per-command-buffer-aliasowanie-po-czasie-życia-i-śledzenie-zależności-zakresów) | brak | llama.cpp ma już obie części: ggml-alloc planuje bufor obliczeń według ostatniego użycia tensorów, a backend Metal stawia barierę tylko przy nakładaniu się zakresów pamięci |
| [T17. Rzadkie bufory KV cache: rezerwacja całego kontekstu i mapowanie stron 256 KiB na żądanie](#t17-rzadkie-bufory-kv-cache-rezerwacja-całego-kontekstu-i-mapowanie-stron-256-kib-na-żądanie) | częściowa | Na CPU iOS strony i tak powstają przy pierwszym zapisie, ale b12110 zeruje bufor KV 12,6 MB; bez zerowania zyskają krótkie elementy, a najdłuższy (957 tokenów) zapełnia prawie cały cache |
| [T18. Decision models: klasyfikacja w jednym przebiegu z readoutem tylko dla kodów odpowiedzi](#t18-decision-models-klasyfikacja-w-jednym-przebiegu-z-readoutem-tylko-dla-kodów-odpowiedzi) | częściowa | To dokładnie obciążenie unpolar, ale llama.cpp już liczy LM head tylko dla ostatniej pozycji i kopiuje stan elementu; readout ograniczony do kodów oszczędza tylko odczyt 43,52 MB wag Q8_0 na pytanie |
| [T19. Własne kernele Metal zamiast MPSGraph](#t19-własne-kernele-metal-zamiast-mpsgraph) | brak | backend Metal llama.cpp od początku ma własne kernele, więc nie ma czego zastępować; migracja uzu z MPSGraph nie ma pomiarów, a iOS liczy bez GPU |
| [T20. Rekurencja Gated DeltaNet ze stanem w rejestrach: prefill token po tokenie i fused krok decode](#t20-rekurencja-gated-deltanet-ze-stanem-w-rejestrach-prefill-token-po-tokenie-i-fused-krok-decode) | wysoka | Op CPU GATED_DELTA_NET w b12110 przechodzi stan głowy (64 KiB) cztery razy na token; przeprowadzenie wiersza przez wszystkie kroki naraz, jak w uzu, daje bit w bit ten sam wynik bez nowych buforów |
| [T21. Causal conv1d w prefillu Gated DeltaNet: pakowanie brzegów i równoległy skan kafelków](#t21-causal-conv1d-w-prefillu-gated-deltanet-pakowanie-brzegów-i-równoległy-skan-kafelków) | częściowa | Ten sam algorytm usunąłby w 18 warstwach GDN transponowany concat, skalarny SSM_CONV i osobne SILU, ale konwolucja to mała część pracy warstwy, a jej udziału w czasie elementu nikt nie zmierzył |
| [T22. Norm-gate Gated DeltaNet w prefillu: jedna simdgroup na głowę](#t22-norm-gate-gated-deltanet-w-prefillu-jedna-simdgroup-na-głowę) | częściowa | Zmiana z #1316 to geometria wątków Metalu; na CPU przenosi się tylko fuzja RMSNorm, wagi i SiLU(z), która łączy trzy małe przejścia na warstwę GDN, więc zysk będzie mały |
| [T23. Stan rekurencyjny w drzewie draftów: weryfikacja GDN z maską przodków, StateAdvance i ShortConv](#t23-stan-rekurencyjny-w-drzewie-draftów-weryfikacja-gdn-z-maską-przodków-stateadvance-i-shortconv) | brak | To część speculative decoding, a unpolar nic nie generuje: nie ma drzewa draftów ani częściowej akceptacji, tylko jedna kopia stanu elementu i liniowy prefill pytania |
| [T24. Reużycie KV między zapytaniami: snapshot stałego prefiksu, kolejne tury i prefiks tekstu](#t24-reużycie-kv-między-zapytaniami-snapshot-stałego-prefiksu-kolejne-tury-i-prefiks-tekstu) | częściowa | 37 tokenów szablonu i systemu jest wspólnych dla elementów, ok. 155 do 161 ms na element, ale snapshot w modelu hybrydowym to trzecia sekwencja z ok. 20 MB stanu, więcej niż 11,1 MB marginesu iPhone'a |
| [T25. Kernel kopiowania zaakceptowanych wierszy KV: wariant tylko dla kluczy i odczyty przed zapisami](#t25-kernel-kopiowania-zaakceptowanych-wierszy-kv-wariant-tylko-dla-kluczy-i-odczyty-przed-zapisami) | brak | Kopie powstają tylko przy akceptacji draftów spekulacji i w pierścieniach okna; unpolar niczego nie generuje, a llama.cpp zapisuje K i V od razu do docelowych komórek |
| [T26. Polityka split-KV i rozmiaru kafelków attention według zajętości GPU](#t26-polityka-split-kv-i-rozmiaru-kafelków-attention-według-zajętości-gpu) | brak | Prefill dzieli klucze dopiero od 16 384 kluczy, reszta polityki dotyczy decode, a unpolar ma do ok. 1 000 kluczy i liczy FA na 4 wątkach CPU iPhone'a. |
| [T27. Wagi kodowane kratowo (trellis, QTIP) z transformacją Kroneckera aktywacji](#t27-wagi-kodowane-kratowo-trellis-qtip-z-transformacją-kroneckera-aktywacji) | brak | To około 2–3 bitów na wagę, poniżej dozwolonego Q8_0, a mniejszy plik nie da marginesu, bo zmapowane wagi to 1,0 MB z 121,8 MB ledgera iOS |
| [T28. Wagi 2-bitowe w modelach Dash](#t28-wagi-2-bitowe-w-modelach-dash) | brak | Wagi 2-bitowe łamią regułę Q8_0, mnożenie działa tylko na GPU (int8 na MXU, Metal przed M5, Vulkan), a żaden commit nie podaje pomiaru |
| [T29. Konwersja int na float przez mantysę (magic number) w iloczynach kwantyzowanych](#t29-konwersja-int-na-float-przez-mantysę-magic-number-w-iloczynach-kwantyzowanych) | brak | trik omija wolną konwersję int na float w SFU GPU Apple i pomaga tylko w GEMV dla M od 2 do 4; na CPU iPhone ggml mnoży Q8_0 na int8, a prefill na Macu nie zyskuje |
| [T30. Mnożenie dla małego M: kafelek BM=8, batched GEMV i rdzeń small-batch przed M5](#t30-mnożenie-dla-małego-m-kafelek-bm8-batched-gemv-i-rdzeń-small-batch-przed-m5) | brak | M od 2 do 16 to weryfikacja speculative decoding; u unpolar to tylko rzadkie ogony ubatchy, które na Macu liczy już few-row MMA llama.cpp dla Q8_0, a na iPhonie CPU |
| [T31. GEMM prefillu przed M5: dekwantyzacja w f32 lub half, większy kafelek i wyrównana kopia A](#t31-gemm-prefillu-przed-m5-dekwantyzacja-w-f32-lub-half-większy-kafelek-i-wyrównana-kopia-a) | częściowa | tylko Mac M4: kernel_mul_mm_q8_0_f32 już trzyma wagi jako half, do sprawdzenia zostaje kafelek 64 tokenów zamiast 32 z regułą dla niepełnego bloku, bez pomiaru dla Q8_0 |
| [T32. Rozmiar kroku prefillu i domyślna długość kontekstu](#t32-rozmiar-kroku-prefillu-i-domyślna-długość-kontekstu) | częściowa | To odpowiednik n_ubatch i n_ctx, które unpolar już mierzy (n_ubatch 128 to 8,75 MB piku więcej), a uzu nie podaje pomiarów, więc nie dokłada danych |
| [T33. Split-K GEMM z osobnym kernelem redukcji i podziałem K w threadgroup](#t33-split-k-gemm-z-osobnym-kernelem-redukcji-i-podziałem-k-w-threadgroup) | częściowa | tylko Mac: kernel_mul_mm w llama.cpp nie dzieli K, a pytanie 38–80 tokenów daje 32–48 threadgroup na macierz 1 024 wierszy; niedociążenia GPU M4 nikt nie zmierzył |
| [T34. Przepakowanie układu wag przy ładowaniu: kafelki MXU i przeplecione wiersze](#t34-przepakowanie-układu-wag-przy-ładowaniu-kafelki-mxu-i-przeplecione-wiersze) | brak | przepakowanie wag przy ładowaniu jest wykluczone (PERF-08, use_extra_bufts = false), a oba układy służą int8 na MXU M5/A19 i decode wag 4-bitowych przed M5 |
| [T35. Format modelu 0.17.0: parametry kwantyzacji zapisane w układzie natywnym dla kerneli](#t35-format-modelu-0170-parametry-kwantyzacji-zapisane-w-układzie-natywnym-dla-kerneli) | brak | GGUF Q8_0 trzyma skalę w każdym bloku 32 wag, a llama.cpp czyta bloki wprost ze zmapowanego pliku bez transpozycji i bez repackingu |
| [T36. Specjalizacja kerneli przez function constants w DSL kerneli](#t36-specjalizacja-kerneli-przez-function-constants-w-dsl-kerneli) | brak | function constants to mechanizm Metalu, który llama.cpp już stosuje z leniwym tworzeniem pipeline'ów; jedyny pomiar uzu to 0,05 ms kroku decode (0,4%) |
| [T37. Rozmiar metallib i czas budowania: przycinanie wariantów, kompresja i sharding](#t37-rozmiar-metallib-i-czas-budowania-przycinanie-wariantów-kompresja-i-sharding) | brak | zyski to czas budowania i rozmiar binarki (95 na 44 MB), a iOS nie linkuje Metalu; prekompilowany metallib jest już opcją buildu llama.cpp (GGML_METAL_EMBED_LIBRARY=OFF) |
| [T38. Rozgrzewka przy ładowaniu: przebiegi na pusto, preheat kerneli i krótka sesja rozgrzewkowa](#t38-rozgrzewka-przy-ładowaniu-przebiegi-na-pusto-preheat-kerneli-i-krótka-sesja-rozgrzewkowa) | częściowa | Świeży proces jest o ok. 14% wolniejszy niż ciepły (karta O13), ale na iOS nie ma kompilacji shaderów, a rozgrzewka pomaga tylko, gdy zdąży przed pierwszym elementem |
| [T39. Strojenie per urządzenie: od DeviceTier i DeviceProfile do reguł z liczby rdzeni i flagi MXU](#t39-strojenie-per-urządzenie-od-devicetier-i-deviceprofile-do-reguł-z-liczby-rdzeni-i-flagi-mxu) | brak | tablice stroiły kernele GPU dla decode i małego M, a iOS liczy na CPU; przenosi się tylko zasada wyboru ścieżki według cech sprzętu zamiast nazwy układu dla karty O06 |
| [T40. Fuzja w RMSNorm: dodanie residuala, kopia shortcut i rotacja Hadamarda](#t40-fuzja-w-rmsnorm-dodanie-residuala-kopia-shortcut-i-rotacja-hadamarda) | brak | ggml-cpu już fuzuje RMS_NORM z MUL i nie kopiuje residuala; zostaje dodawanie residuala, jedno przejście po 0,26 MB na normę przy n_ubatch 64 |
| [T41. Projekcje scalone w jeden GEMM i wycofanie fused MLP](#t41-projekcje-scalone-w-jeden-gemm-i-wycofanie-fused-mlp) | częściowa | qwen35 w b12110 mnoży to samo wejście 6 razy w warstwie GDN, uzu 2 razy; na iOS scalona macierz powiększa bufor F32 BLAS-u o ok. 8,5 MB, więc najpierw Mac i karta O07 |
| [T42. Bufory scratch i tablice wag bez zerowania](#t42-bufory-scratch-i-tablice-wag-bez-zerowania) | częściowa | W b12110 wagi (mmap) i bufor obliczeń nie są zerowane, a stan rekurencyjny i tak jest cały zapisywany; zostają KV 12,6 MB (zysk dla krótkich elementów) i metadane grafu poprawione po b12110 |
| [T43. Geometria dispatchy elementwise i usuwanie drobnych dispatchy](#t43-geometria-dispatchy-elementwise-i-usuwanie-drobnych-dispatchy) | brak | strojenie threadgroup i usuwanie kopii w kernelach Metal, mierzone na krokach decode i drafta; iOS liczy na CPU, a llama.cpp ma własne kernele elementwise |
| [T44. Aktywne odpytywanie zakończenia pracy Metal zamiast blokującego oczekiwania](#t44-aktywne-odpytywanie-zakończenia-pracy-metal-zamiast-blokującego-oczekiwania) | brak | Zysk to 16 µs na oczekiwanie na command buffer Metal (PR #1098); iOS liczy tylko na CPU, a na Macu kilka oczekiwań w elemencie trwającym setki ms nic nie zmienia |
| [T45. Maska attention liczona w kernelu: causal, sliding window i maska przedziałowa](#t45-maska-attention-liczona-w-kernelu-causal-sliding-window-i-maska-przedziałowa) | brak | Maska llama.cpp to jeden tensor F16 na ubatch dla 6 warstw (najwyżej ok. 0,13 MB), który koduje też sekwencje po seq_cp, a qwen35 nie ma sliding window. |
| [T46. KV cache sliding window jako bufor pierścieniowy o rozmiarze okna](#t46-kv-cache-sliding-window-jako-bufor-pierścieniowy-o-rozmiarze-okna) | brak | qwen35 nie ma warstw z oknem przesuwnym, a jego 6 warstw attention potrzebuje całego kontekstu |
| [T47. Bramka sigmoid wyjścia attention w epilogu kernela](#t47-bramka-sigmoid-wyjścia-attention-w-epilogu-kernela) | częściowa | qwen35 w b12110 liczy bramkę attention trzema osobnymi opami w 6 warstwach na CPU iPhone'a, ale to praca elementwise o niezmierzonym udziale, a fuzja wymaga patcha llama.cpp. |
| [T48. Współdzielony KV cache między warstwami i sama projekcja Q w warstwach, które go czytają](#t48-współdzielony-kv-cache-między-warstwami-i-sama-projekcja-q-w-warstwach-które-go-czytają) | brak | qwen35 nie dzieli KV między warstwami: każda z 6 warstw attention ma własne K i V w 12,6 MB KV cache. |
| [T49. QSA: rzadka attention blokowa z indekserem i top-k bloków](#t49-qsa-rzadka-attention-blokowa-z-indekserem-i-top-k-bloków) | brak | QSA wymaga modelu trenowanego z indekserem, a attention qwen35 jest gęsta; indekser działa tylko na Metalu i Vulkanie. |
| [T50. Radix top-k na GPU dla puli kandydatów i wyboru bloków](#t50-radix-top-k-na-gpu-dla-puli-kandydatów-i-wyboru-bloków) | brak | Kernel wybiera top-k po słowniku dla draftera i bloki dla QSA; unpolar liczy softmax tylko po kilku kodach opcji i nie potrzebuje top-k. |
| [T51. Drafting sprzężony z samplingiem przez wspólny szum Gumbela](#t51-drafting-sprzężony-z-samplingiem-przez-wspólny-szum-gumbela) | brak | Sprzęga losowanie draftu z samplerem modelu docelowego; unpolar nie losuje tokenów, tylko czyta softmax z temperaturą po logitach kodów opcji. |
| [T52. Tańsze pomiary w ścieżce zapytania: subskrypcje IOReport wielokrotnego użytku i statystyki bez kopii na token](#t52-tańsze-pomiary-w-ścieżce-zapytania-subskrypcje-ioreport-wielokrotnego-użytku-i-statystyki-bez-kopii-na-token) | brak | Zmiany obniżają koszt pomiaru energii IOReport i statystyk generowanych tokenów, a nie inferencji; unpolar nie generuje tokenów |
| [T53. Jeden fused kernel samplingu: bitmask, temperatura, top-k, top-p, min-p i Gumbel-max](#t53-jeden-fused-kernel-samplingu-bitmask-temperatura-top-k-top-p-min-p-i-gumbel-max) | brak | unpolar niczego nie sampluje: bierze logity kodów opcji na ostatniej pozycji i liczy z nich softmax z temperaturą, bez bitmaski, top-k, top-p, min-p i losowania |
| [T54. MoE: od dwuprzebiegowego matmul ekspertów do jednego persistent kernela warstwy](#t54-moe-od-dwuprzebiegowego-matmul-ekspertów-do-jednego-persistent-kernela-warstwy) | brak | qwen35 to model gęsty bez routera i ekspertów, a MoeMega to kernel Metal dla GPU Apple9 i nowszych, zyskujący w decode i małych batchach |
| [T55. N-gram embeddings z tabeli na dysku: deduplikacja odczytów, ominięcie page cache i overlap z GPU](#t55-n-gram-embeddings-z-tabeli-na-dysku-deduplikacja-odczytów-ominięcie-page-cache-i-overlap-z-gpu) | brak | qwen35 nie ma tablic n-gramów, a jego wagi to zmapowany plik Q8_0, w którym skala już leży obok 32 kodów bloku |
| [T56. Jeden załadowany model dla wielu sesji czatu](#t56-jeden-załadowany-model-dla-wielu-sesji-czatu) | brak | llama.cpp już oddziela wagi (llama_model) od stanu (llama_context), a handler unpolar ma jeden model i jeden kontekst z dwiema sekwencjami |
| [T57. Kwantyzowane tablice embeddingów: osobne wejście i wyjście, PLE i kratowy D4S4](#t57-kwantyzowane-tablice-embeddingów-osobne-wejście-i-wyjście-ple-i-kratowy-d4s4) | brak | tablica embeddingów pico-t jest już Q8_0, wiązana i mapowana z pliku; D4S4 ma ok. 2 bity na wagę (poniżej Q8_0), a qwen35 nie ma PLE ani osobnej tablicy wyjścia |
| [T58. Backend Vulkan: kernele Slang, planner matmul i cooperative matrix int8 oraz fp16](#t58-backend-vulkan-kernele-slang-planner-matmul-i-cooperative-matrix-int8-oraz-fp16) | brak | unpolar nie używa Vulkana; iloczyny int8 aktywacji i wag są już na CPU w llama.cpp jako Q8_0 × Q8_0, a przejście na nie to karta O07 bez tych shaderów |
| [T59. Runtime Vulkan: polityka pamięci, pipeline cache, timeline semaphore i dzielenie pracy pod watchdog](#t59-runtime-vulkan-polityka-pamięci-pipeline-cache-timeline-semaphore-i-dzielenie-pracy-pod-watchdog) | brak | runtime Vulkana dla Linuksa, Windowsa i Androida; unpolar liczy na CPU (iOS) i w Metalu (Mac), a watchdog dotyczy sekundowych submitów GPU |

## Oś czasu optymalizacji

Liczba kandydatów (commitów związanych z wydajnością) rośnie z czasem: 23 w drugiej połowie 2025 roku, 31 w pierwszym kwartale 2026, 70 w drugim, 74 w trzecim i 175 od października do 10 grudnia 2026.

- **2025-07 – 2025-12: hybryda z MPSGraph i pierwsze własne kernele.** Kod silnika trafił do repozytorium jednym commitem [`76a04421d803`](https://github.com/trymirai/uzu/commit/76a04421d803b1850031579102e8e42a8e6729f2) (2025-07-05): warstwy liniowe jako grafy MPSGraph, attention, normy, RoPE i sampling jako ręczne kernele Metal ([T19. Własne kernele Metal zamiast MPSGraph](#t19-własne-kernele-metal-zamiast-mpsgraph)). [`12e103b34623`](https://github.com/trymirai/uzu/commit/12e103b346239a46df1b2933899012a3188cc2f6) ([#25](https://github.com/trymirai/uzu/pull/25)) zastąpił kwantyzowane warstwy liniowe MPSGraph własnymi kernelami qmm i qmv ([T3. Afiniczna kwantyzacja grupowa wag: skala z biasem lub zero-pointem, wariant symetryczny i grupa 16](#t3-afiniczna-kwantyzacja-grupowa-wag-skala-z-biasem-lub-zero-pointem-wariant-symetryczny-i-grupa-16)). Dalej: domyślne rozmiary kroku prefillu i kontekstu zależne od platformy ([`43fb2e91a2c7`](https://github.com/trymirai/uzu/commit/43fb2e91a2c72794fc9d1b91ca921824435c1035), [T32. Rozmiar kroku prefillu i domyślna długość kontekstu](#t32-rozmiar-kroku-prefillu-i-domyślna-długość-kontekstu)), pierwsze MoE ([`85f732ed1d7c`](https://github.com/trymirai/uzu/commit/85f732ed1d7c813d08728a7c1e05bba9c47a2b63), [#37](https://github.com/trymirai/uzu/pull/37), [T54. MoE: od dwuprzebiegowego matmul ekspertów do jednego persistent kernela warstwy](#t54-moe-od-dwuprzebiegowego-matmul-ekspertów-do-jednego-persistent-kernela-warstwy)), tryby reużycia kontekstu ([`1315ad8df554`](https://github.com/trymirai/uzu/commit/1315ad8df5549145eb0f5b523216c03607c0b374), [#40](https://github.com/trymirai/uzu/pull/40), [T24. Reużycie KV między zapytaniami: snapshot stałego prefiksu, kolejne tury i prefiks tekstu](#t24-reużycie-kv-między-zapytaniami-snapshot-stałego-prefiksu-kolejne-tury-i-prefiks-tekstu)) oraz drzewo spekulacji z samplingiem sprzężonym przez szum Gumbela ([`fcfdfa2ba3aa`](https://github.com/trymirai/uzu/commit/fcfdfa2ba3aa3306b71eca6b5ee4a05c8fe28610), [#50](https://github.com/trymirai/uzu/pull/50), [T7. Weryfikacja drzewa draftów w jednym przebiegu modelu docelowego](#t7-weryfikacja-drzewa-draftów-w-jednym-przebiegu-modelu-docelowego), [T51. Drafting sprzężony z samplingiem przez wspólny szum Gumbela](#t51-drafting-sprzężony-z-samplingiem-przez-wspólny-szum-gumbela)).
- **2026-01 – 2026-03: koniec MPSGraph.** Wydanie 0.1.7 ([`cc8f1240f438`](https://github.com/trymirai/uzu/commit/cc8f1240f438fd0e48a06d86ac22e6bbcd1195dc), 2026-01-18) usunęło ostatnie pliki MPSGraph; pełnoprecyzyjne mnożenia przeszły na ręczne GEMM i GEMV wywodzące się z kerneli „steel” MLX ([T1. Jeden kernel GEMM: prolog wag, rdzeń MMA i transformacja wyjścia](#t1-jeden-kernel-gemm-prolog-wag-rdzeń-mma-i-transformacja-wyjścia)). [`42a6bf8228dc`](https://github.com/trymirai/uzu/commit/42a6bf8228dcac3a9f860c40ff49d9b3572185b7) ([#97](https://github.com/trymirai/uzu/pull/97)) zastąpił crate `metal` własnymi bindingami `mtl-rs`, co później umożliwiło model poleceń Metal 4 ([T15. Własne bindingi Metal i model poleceń Metal 4: command buffers, argument tables i residency sets](#t15-własne-bindingi-metal-i-model-poleceń-metal-4-command-buffers-argument-tables-i-residency-sets)). [`4dfd4df11c7e`](https://github.com/trymirai/uzu/commit/4dfd4df11c7ebf9b22eabea50c37384d1055f9f9) ([#252](https://github.com/trymirai/uzu/pull/252)) usunął przebiegi rozgrzewkowe na pusto ([T38. Rozgrzewka przy ładowaniu: przebiegi na pusto, preheat kerneli i krótka sesja rozgrzewkowa](#t38-rozgrzewka-przy-ładowaniu-przebiegi-na-pusto-preheat-kerneli-i-krótka-sesja-rozgrzewkowa)).
- **2026-04 – 2026-06: jednostki macierzowe M5 i Qwen3.5.** GEMM na MXU przez Metal Performance Primitives ([`bb72fd42e321`](https://github.com/trymirai/uzu/commit/bb72fd42e32190e015f3b63180a3128704281644), [#273](https://github.com/trymirai/uzu/pull/273); [`4971bc88ff46`](https://github.com/trymirai/uzu/commit/4971bc88ff4612973183cc0bba66d11a1babc330), [#350](https://github.com/trymirai/uzu/pull/350), [T2. GEMM na jednostkach macierzowych M5 (MXU) przez Metal Performance Primitives](#t2-gemm-na-jednostkach-macierzowych-m5-mxu-przez-metal-performance-primitives)), konwersja int na float przez mantysę ([`d96d08917ab5`](https://github.com/trymirai/uzu/commit/d96d08917ab5a3d59eeb78f6900865160d984727), [#330](https://github.com/trymirai/uzu/pull/330), [T29. Konwersja int na float przez mantysę (magic number) w iloczynach kwantyzowanych](#t29-konwersja-int-na-float-przez-mantysę-magic-number-w-iloczynach-kwantyzowanych)), kafelek BM=8 dla małego M ([`df26ead54a84`](https://github.com/trymirai/uzu/commit/df26ead54a8484f6f30ea8953c55d9d4e5c59d3e), [#340](https://github.com/trymirai/uzu/pull/340), [T30. Mnożenie dla małego M: kafelek BM=8, batched GEMV i rdzeń small-batch przed M5](#t30-mnożenie-dla-małego-m-kafelek-bm8-batched-gemv-i-rdzeń-small-batch-przed-m5)), Qwen3.5 z warstwami Gated DeltaNet ([`98304ccf0a10`](https://github.com/trymirai/uzu/commit/98304ccf0a10d5f2c9eb75352e57ede14bbe76bf), [#299](https://github.com/trymirai/uzu/pull/299), [T20. Rekurencja Gated DeltaNet ze stanem w rejestrach: prefill token po tokenie i fused krok decode](#t20-rekurencja-gated-deltanet-ze-stanem-w-rejestrach-prefill-token-po-tokenie-i-fused-krok-decode)), rzadkie bufory KV cache ([`28fed454ee07`](https://github.com/trymirai/uzu/commit/28fed454ee07312050dd0ad2892297640ebfd96f), [#434](https://github.com/trymirai/uzu/pull/434), [T17. Rzadkie bufory KV cache: rezerwacja całego kontekstu i mapowanie stron 256 KiB na żądanie](#t17-rzadkie-bufory-kv-cache-rezerwacja-całego-kontekstu-i-mapowanie-stron-256-kib-na-żądanie)), jeden kernel kwantyzowanego GEMM ([`7ade24dfd1f0`](https://github.com/trymirai/uzu/commit/7ade24dfd1f0d79d1bd833cd60d044582996721e), [#432](https://github.com/trymirai/uzu/pull/432), [T3. Afiniczna kwantyzacja grupowa wag: skala z biasem lub zero-pointem, wariant symetryczny i grupa 16](#t3-afiniczna-kwantyzacja-grupowa-wag-skala-z-biasem-lub-zero-pointem-wariant-symetryczny-i-grupa-16)) i pierwsze kernele weryfikacji drzewa dla warstw GDN ([`5f01024ba4e5`](https://github.com/trymirai/uzu/commit/5f01024ba4e59ee72759b9e01a195c4e45214bf0), [#569](https://github.com/trymirai/uzu/pull/569), [T23. Stan rekurencyjny w drzewie draftów: weryfikacja GDN z maską przodków, StateAdvance i ShortConv](#t23-stan-rekurencyjny-w-drzewie-draftów-weryfikacja-gdn-z-maską-przodków-stateadvance-i-shortconv)).
- **2026-07 – 2026-09: speculative decoding z drafterem i kwantyzacja aktywacji.** Chunked prefill GDN ([`6597e3beb7f7`](https://github.com/trymirai/uzu/commit/6597e3beb7f71c1010410bd85121b60c759516aa), [#589](https://github.com/trymirai/uzu/pull/589), [T5. Chunked prefill Gated DeltaNet w postaci WY/UT na jednostkach macierzowych](#t5-chunked-prefill-gated-deltanet-w-postaci-wyut-na-jednostkach-macierzowych)), budowa drzewa draftów na GPU ([`a9853515541f`](https://github.com/trymirai/uzu/commit/a9853515541f498142c34ba13521ca1b28870292), [#628](https://github.com/trymirai/uzu/pull/628), [T10. Budowa drzewa draftów na GPU bez przerwy na CPU między drafterem a weryfikatorem](#t10-budowa-drzewa-draftów-na-gpu-bez-przerwy-na-cpu-między-drafterem-a-weryfikatorem)), Weaver ([`50fbd82b772a`](https://github.com/trymirai/uzu/commit/50fbd82b772a576775b19ff379e7951b4cd86deb), [#637](https://github.com/trymirai/uzu/pull/637), [T9. Weaver: drzewo draftów z uczonym re-rankingiem, confidence head i kształtami drzewa per urządzenie](#t9-weaver-drzewo-draftów-z-uczonym-re-rankingiem-confidence-head-i-kształtami-drzewa-per-urządzenie)) i podłączenie speculatora DFlash w miejsce statystycznych speculatorów na CPU ([`762cba252694`](https://github.com/trymirai/uzu/commit/762cba25269434dbf58c0834231fa28092c1ac2b), [#640](https://github.com/trymirai/uzu/pull/640), [T8. DFlash: blokowy drafter i obcięcie jego prefillu oraz readoutu](#t8-dflash-blokowy-drafter-i-obcięcie-jego-prefillu-oraz-readoutu)). Na MXU doszły iloczyny int8 z kwantyzacją aktywacji ([`be76599ed8c2`](https://github.com/trymirai/uzu/commit/be76599ed8c21b05046ae2083bad74b67a7d8f88), [#614](https://github.com/trymirai/uzu/pull/614); [`4978ea27a1f0`](https://github.com/trymirai/uzu/commit/4978ea27a1f0f366043ba6dcd07eb6c349d97632), [#649](https://github.com/trymirai/uzu/pull/649), [T14. Kwantyzacja aktywacji do int8 (A8W8, A8W4) i iloczyny int8 na MXU](#t14-kwantyzacja-aktywacji-do-int8-a8w8-a8w4-i-iloczyny-int8-na-mxu)). MXFP4 wszedł i został wycofany tego samego dnia ([`49ce0ceeb652`](https://github.com/trymirai/uzu/commit/49ce0ceeb65284d1ad69949e4eb77a226c3597bc), [#769](https://github.com/trymirai/uzu/pull/769), revert [#804](https://github.com/trymirai/uzu/pull/804)). Format modelu 0.17.0 zapisał parametry kwantyzacji w układzie natywnym dla kerneli ([`2095266fa727`](https://github.com/trymirai/uzu/commit/2095266fa72793f2fb3844662a06c9a5f1ea51c0), [#863](https://github.com/trymirai/uzu/pull/863), [T35. Format modelu 0.17.0: parametry kwantyzacji zapisane w układzie natywnym dla kerneli](#t35-format-modelu-0170-parametry-kwantyzacji-zapisane-w-układzie-natywnym-dla-kerneli)).
- **2026-10 – 2026-12: model poleceń Metal 4, formaty Mirai, Vulkan i klasyfikacja.** Model poleceń Metal 4 ([`2f0737834475`](https://github.com/trymirai/uzu/commit/2f07378344758bba7829baa9a8a1ecd544412a0e), [#796](https://github.com/trymirai/uzu/pull/796), [T15. Własne bindingi Metal i model poleceń Metal 4: command buffers, argument tables i residency sets](#t15-własne-bindingi-metal-i-model-poleceń-metal-4-command-buffers-argument-tables-i-residency-sets)), grupowana attention z fuzją GQA dla krótkich sufiksów ([`74f5d52a0a51`](https://github.com/trymirai/uzu/commit/74f5d52a0a510a47e798037e9e2437c322aaec9c), [#879](https://github.com/trymirai/uzu/pull/879), [T6. Grupowany kernel attention z fuzją GQA dla krótkich sufiksów](#t6-grupowany-kernel-attention-z-fuzją-gqa-dla-krótkich-sufiksów)), wektoryzowana transformacja Hadamarda ([`c92723bdc04e`](https://github.com/trymirai/uzu/commit/c92723bdc04e40f55286de458a457172ce62c5b6), [#910](https://github.com/trymirai/uzu/pull/910), [T12. Randomized Hadamard Transform: incoherence processing z fuzją w normie, embeddingu i epilogu GEMM](#t12-randomized-hadamard-transform-incoherence-processing-z-fuzją-w-normie-embeddingu-i-epilogu-gemm)), wagi trellis ([`333c5f2b6125`](https://github.com/trymirai/uzu/commit/333c5f2b61253102dd7a0637a5d95984b93d63c0), [#1004](https://github.com/trymirai/uzu/pull/1004), [T27. Wagi kodowane kratowo (trellis, QTIP) z transformacją Kroneckera aktywacji](#t27-wagi-kodowane-kratowo-trellis-qtip-z-transformacją-kroneckera-aktywacji)), konwolucja GDN w prefillu ([`e744e7cf4dc5`](https://github.com/trymirai/uzu/commit/e744e7cf4dc52e14f127d201aa04d24efb07a0c7), [#978](https://github.com/trymirai/uzu/pull/978), [T21. Causal conv1d w prefillu Gated DeltaNet: pakowanie brzegów i równoległy skan kafelków](#t21-causal-conv1d-w-prefillu-gated-deltanet-pakowanie-brzegów-i-równoległy-skan-kafelków)), decision models ([`d1b906462267`](https://github.com/trymirai/uzu/commit/d1b9064622677650253fb26c8300cd7fba38e026), [#1031](https://github.com/trymirai/uzu/pull/1031), [T18. Decision models: klasyfikacja w jednym przebiegu z readoutem tylko dla kodów odpowiedzi](#t18-decision-models-klasyfikacja-w-jednym-przebiegu-z-readoutem-tylko-dla-kodów-odpowiedzi)), jeden zestaw kerneli attention dla układów przed M5, czytający KV cache w INT8 ([`0b2a36633670`](https://github.com/trymirai/uzu/commit/0b2a3663367002625a488c0f7dba3529d51c18ee), [#1059](https://github.com/trymirai/uzu/pull/1059), [T6. Grupowany kernel attention z fuzją GQA dla krótkich sufiksów](#t6-grupowany-kernel-attention-z-fuzją-gqa-dla-krótkich-sufiksów), [T13. KV cache w INT8: wiersze obrócone Hadamardem, skale bf16 na wiersz i kafelki pod MMA](#t13-kv-cache-w-int8-wiersze-obrócone-hadamardem-skale-bf16-na-wiersz-i-kafelki-pod-mma)), przepakowanie wag przy ładowaniu ([`48d8469b327a`](https://github.com/trymirai/uzu/commit/48d8469b327a69e528e516d7a28dc1de475b8450), [#1100](https://github.com/trymirai/uzu/pull/1100), [T34. Przepakowanie układu wag przy ładowaniu: kafelki MXU i przeplecione wiersze](#t34-przepakowanie-układu-wag-przy-ładowaniu-kafelki-mxu-i-przeplecione-wiersze)) i usunięcie przerwy na CPU między drafterem a weryfikatorem ([`52eed7da2718`](https://github.com/trymirai/uzu/commit/52eed7da27185ac8fe22bce0882cd1c88260e0fb), [T10. Budowa drzewa draftów na GPU bez przerwy na CPU między drafterem a weryfikatorem](#t10-budowa-drzewa-draftów-na-gpu-bez-przerwy-na-cpu-między-drafterem-a-weryfikatorem)). Od 13 listopada powstaje backend Vulkan ([T58. Backend Vulkan: kernele Slang, planner matmul i cooperative matrix int8 oraz fp16](#t58-backend-vulkan-kernele-slang-planner-matmul-i-cooperative-matrix-int8-oraz-fp16), [T59. Runtime Vulkan: polityka pamięci, pipeline cache, timeline semaphore i dzielenie pracy pod watchdog](#t59-runtime-vulkan-polityka-pamięci-pipeline-cache-timeline-semaphore-i-dzielenie-pracy-pod-watchdog)). Pod koniec okresu MoE zostało usunięte ([`a6aec1562689`](https://github.com/trymirai/uzu/commit/a6aec1562689ced7ca6c4446551f60c20ff1492e), [#1267](https://github.com/trymirai/uzu/pull/1267)) i napisane od nowa jako jeden persistent kernel ([`7c084b0a9081`](https://github.com/trymirai/uzu/commit/7c084b0a90817ecb18100cacf777699e0a1cd46c), [#1272](https://github.com/trymirai/uzu/pull/1272), [T54. MoE: od dwuprzebiegowego matmul ekspertów do jednego persistent kernela warstwy](#t54-moe-od-dwuprzebiegowego-matmul-ekspertów-do-jednego-persistent-kernela-warstwy)), a specjalizacja przez function constants usunęła przełączniki w czasie działania z kerneli ([`112c12356a82`](https://github.com/trymirai/uzu/commit/112c12356a82cc5ec6c3b5075f87f979ae0f59cd), [#1359](https://github.com/trymirai/uzu/pull/1359), [T36. Specjalizacja kerneli przez function constants w DSL kerneli](#t36-specjalizacja-kerneli-przez-function-constants-w-dsl-kerneli)).

## Techniki

### T1. Jeden kernel GEMM: prolog wag, rdzeń MMA i transformacja wyjścia

![T1: Jeden kernel GEMM: prolog wag, rdzeń MMA i transformacja wyjścia](trymirai--uzu/t1.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`10b86ceca51c`](https://github.com/trymirai/uzu/commit/10b86ceca51ca482b7519e2b69eb1713d966357a) wprowadzenie: GEMM w DSL, kafelki jako function constants jednego kernela, [`9e6fe067b2dd`](https://github.com/trymirai/uzu/commit/9e6fe067b2dd34a50141260dbe5cc3109235ce91) wspólny wybór GEMV, split-K i GEMM dla wszystkich backendów, [`fff0a55290d0`](https://github.com/trymirai/uzu/commit/fff0a55290d05c2beb21dda48bee38633713bab7) poprawka: stałe rozgałęziają się do szablonów kompilowanych, [`77cec2664b2a`](https://github.com/trymirai/uzu/commit/77cec2664b2a884a670d87a2bd5251e66761523d) usunięcie split-K i batched matmul, [`5c3dc00df293`](https://github.com/trymirai/uzu/commit/5c3dc00df2930898d0d4281b50c0f33a3bc024d6) zunifikowany GEMM: prolog B, rdzeń MXU albo simdgroup, transformacja wyjścia, [`7ade24dfd1f0`](https://github.com/trymirai/uzu/commit/7ade24dfd1f0d79d1bd833cd60d044582996721e) rozszerzenie na wagi kwantyzowane, [`db8613d5754c`](https://github.com/trymirai/uzu/commit/db8613d5754c66096f5f3a520a807eafb8fd4497) osobne typy aktywacji, wag i wyjścia, [`5e16f9030351`](https://github.com/trymirai/uzu/commit/5e16f90303519c22c5ffa8354860aee92d3f2693) strojenie: simdgroup MMA z operandami bf16/half i akumulatorem float, [`b7c757f6b9f6`](https://github.com/trymirai/uzu/commit/b7c757f6b9f66a228154de7ffd826a000fd97e31) tabele polityki oddzielone od legalności |
| PR | [#213](https://github.com/trymirai/uzu/pull/213), [#253](https://github.com/trymirai/uzu/pull/253), [#255](https://github.com/trymirai/uzu/pull/255), [#258](https://github.com/trymirai/uzu/pull/258), [#411](https://github.com/trymirai/uzu/pull/411), [#432](https://github.com/trymirai/uzu/pull/432), [#451](https://github.com/trymirai/uzu/pull/451), [#599](https://github.com/trymirai/uzu/pull/599), [#688](https://github.com/trymirai/uzu/pull/688) |
| unpolar | **brak**: `kernel_mul_mm_q8_0_f32` w llama.cpp b12110 ma na Macu ten sam podział (dekwantyzacja kafelka wag do half, rdzeń simdgroup 8×8 z akumulatorami float), epilogi uzu służą RHT i soft cap, a iOS liczy na CPU |

**Problem.** Na początku 2026 GEMM w uzu to „steel” przejęty z MLX: około 24 funkcji `steel_gemm_*` generowanych makrami na każdy typ danych. Od 2026-04 doszedł osobny `gemm_mpp.metal` dla jednostek macierzowych M5 ([T2](#t2-gemm-na-jednostkach-macierzowych-m5-mxu-przez-metal-performance-primitives)), a wagi kwantyzowane szły przez własne kernele QMM (`qmm_transposed`, `_64x64`, `_wide`). Każda rodzina miała własny dispatch, testy i strojenie, a nowy format wag albo nowy epilog trzeba było dopisywać w kilku miejscach.

**Mechanizm.**

1. [#213](https://github.com/trymirai/uzu/pull/213): matmul przechodzi do DSL kerneli ([T36](#t36-specjalizacja-kerneli-przez-function-constants-w-dsl-kerneli)); rozmiary kafelka stają się function constants jednego kernela `MatmulGemm`. Port podawał je jako wartości czasu wykonania do nieszablonowych loaderów. [#255](https://github.com/trymirai/uzu/pull/255) („fix matmul perf”) rozgałęzia się po stałych do szablonów `gemm_dispatch<T, BM, BN, BK, WM, WN, MN_aligned, K_aligned>` (makro `GEMM_DISPATCH` dla 7 kształtów), więc po specjalizacji kompilator usuwa martwe gałęzie.
2. [#253](https://github.com/trymirai/uzu/pull/253): jedna funkcja `choose_matmul_dispatch_descriptor` dla wszystkich backendów wybiera GEMV (M ≤ 8), split-K albo GEMM. [#258](https://github.com/trymirai/uzu/pull/258) po trzech dniach usunął split-K (pusty opis PR); wrócił później jako [T33](#t33-split-k-gemm-z-osobnym-kernelem-redukcji-i-podziałem-k-w-threadgroup).
3. [#411](https://github.com/trymirai/uzu/pull/411) („gemm & gemm mpp -> unified gemm”): jeden `matmul/gemm/gemm.metal` z trzech części: prolog B (`FullPrecision`, `ScaleBiasDequant` jak w MLX, `ScaleZeroPointDequant` jak w AWQ), rdzeń MMA wybierany przez `USE_MXU` (`mxu_mma_core.h` albo `simdgroup_mma_core.h`) i transformacja wyjścia; wyrównanie jako flaga bitowa `SPECIALIZE`. [#432](https://github.com/trymirai/uzu/pull/432) przeniósł tu kwantyzowany GEMM ([T3](#t3-afiniczna-kwantyzacja-grupowa-wag-skala-z-biasem-lub-zero-pointem-wariant-symetryczny-i-grupa-16)), a [#451](https://github.com/trymirai/uzu/pull/451) wprowadził osobne typy `AT`, `BT`, `DT` jako `VARIANTS`.
4. [#599](https://github.com/trymirai/uzu/pull/599): `SimdgroupMMA<AccumulatorT, ROWS, COLS, LeftT, RightT>` mnoży macierze operandów bf16/half z akumulatorem float; fragmenty są ładowane jako `AT`/`BT`, bez poszerzania do typu akumulatora.
5. [#688](https://github.com/trymirai/uzu/pull/688): strojone tabele trafiają do `gemm/policy.rs`, warunki legalności do `gemm/selection.rs`.

W HEAD kernel `Gemm` ma trzy rdzenie (`MxuMmaCore`, `SmallBatchMmaCore`, `SimdgroupMmaCore`), prolog A (`FullPrecision`, `Int8Symmetric` z [T14](#t14-kwantyzacja-aktywacji-do-int8-a8w8-a8w4-i-iloczyny-int8-na-mxu), `PackedHalf` z [T30](#t30-mnożenie-dla-małego-m-kafelek-bm8-batched-gemv-i-rdzeń-small-batch-przed-m5)), prolog B także z `ScaleSymmetricDequant`, 14 kafelków i klauzule `CONSTRAINT`, które wycinają niedozwolone kombinacje. Transformacja wyjścia to flagi `GemmDTransform`: SCALE, BIAS, RHT ([T12](#t12-randomized-hadamard-transform-incoherence-processing-z-fuzją-w-normie-embeddingu-i-epilogu-gemm)) i SOFT_CAP; ACCUMULATE z #411 w HEAD już nie istnieje.

**Efekt.**

- PR #432 (czas GPU, „Baseline” wobec „Unified”, sprzęt niepodany): „sb/bf16/gs128/M[32]N[14336]K[4096] | 2799.0 µs | 955.6 µs | **−65.9%**”, „sb/bf16/gs128/M[64]N[14336]K[4096] | 2569.7 µs | 2386.6 µs | −7.1%”, „sb/bf16/gs128/M[128]N[14336]K[4096] | 4731.1 µs | 4391.3 µs | −7.2%”, regresja „sb/bf16/gs128/M[5]N[14336]K[4096] | 484.4 µs | 533.1 µs | +10.1%”.
- Interpretacja: duży spadek przy M=32 usuwa głównie anomalię starego routingu: stary kernel był przy M=32 wolniejszy niż przy M=48 (2431,6 µs). Wiersze M=64 i M=128 tej samej tabeli mieszczą się między −15,4% a +1,4% (zp/f16/gs64/M[64]).
- #411 ma w liście commitów „perf parity” bez liczb; #213, #255, #451, #599 i #688 nie podają pomiarów.

**Koszty i ograniczenia.** Przestrzeń wariantów rośnie multiplikatywnie, co później wymusiło przycinanie wariantów i dzielenie metallib ([T37](#t37-rozmiar-metallib-i-czas-budowania-przycinanie-wariantów-kompresja-i-sharding)). #255 pokazuje granicę function constants: pomagają tylko wtedy, gdy kod pod nimi ma kształt znany w czasie kompilacji. Prolog A `PackedHalf` wiąże kernele produkujące aktywacje z układem oczekiwanym przez GEMM.

**Jak przenieść do innych silników.** Jeden szablon GEMM z trzema niezależnymi osiami: prolog operandów (format wag i aktywacji), rdzeń MMA na rodzaj sprzętu i epilog z flag. Wybór kafelka jako czysta funkcja kształtu, oddzielona od sprawdzania legalności; specjalizacja w czasie kompilacji i jawne ograniczenia kombinacji.

**Przydatność dla unpolar.** Brak. Na Macu prefill Q8_0 liczy `kernel_mul_mm_q8_0_f32`, szablon z funkcją `dequantize_q8_0`, który kładzie kafelek wag do pamięci threadgroup jako `half` i mnoży macierze `half` 8×8, sumując do akumulatorów `simdgroup_float8x8` ([raport llama.cpp, T51](ggml-org--llama.cpp.md#t51-mnożenia-macierzy-na-metalu-simdgroup-mul_mm-few-row-mma-mat-vec-i-kernele-q8_0)), czyli ten sam podział na prolog i rdzeń. Epilogi uzu z HEAD obsługują RHT i soft cap, których model `qwen35` w Q8_0 nie używa. Na iOS mnożenia liczy CPU, a backend CPU uzu to skalarna referencja, więc nie ma tu kodu do przeniesienia.

### T2. GEMM na jednostkach macierzowych M5 (MXU) przez Metal Performance Primitives

![T2: GEMM na jednostkach macierzowych M5 (MXU) przez Metal Performance Primitives](trymirai--uzu/t2.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`10b86ceca51c`](https://github.com/trymirai/uzu/commit/10b86ceca51ca482b7519e2b69eb1713d966357a) usunięcie przejętych z MLX kerneli NAX, [`bb72fd42e321`](https://github.com/trymirai/uzu/commit/bb72fd42e32190e015f3b63180a3128704281644) wprowadzenie: `gemm_mpp.metal` z `matmul2d`, [`4971bc88ff46`](https://github.com/trymirai/uzu/commit/4971bc88ff4612973183cc0bba66d11a1babc330) fragmenty ładowane z pamięci urządzenia prosto do rejestrów, [`5c3dc00df293`](https://github.com/trymirai/uzu/commit/5c3dc00df2930898d0d4281b50c0f33a3bc024d6) rdzeń MXU w zunifikowanym GEMM, kafelek 128×128 i porządek Mortona, [`d32e99756973`](https://github.com/trymirai/uzu/commit/d32e997569737596c79a7dc4d3a54f680a8a00a5) rozszerzenie na wagi kwantyzowane, [`709eb931a79b`](https://github.com/trymirai/uzu/commit/709eb931a79b5c44312f5d3851e137126ff74c1c) strojenie: kafelki 16-wierszowe dla małego M, [`3a4ff207c453`](https://github.com/trymirai/uzu/commit/3a4ff207c453578ca935c536f8715339e104aff9) tryb relaxed i samo mnożenie bez akumulacji, [`6c4fa4f04e83`](https://github.com/trymirai/uzu/commit/6c4fa4f04e8361a0ec0bf0414ea68b552f9c57f1) usunięcie ścieżki paired multiply i nieużywanych kształtów |
| PR | [#213](https://github.com/trymirai/uzu/pull/213), [#273](https://github.com/trymirai/uzu/pull/273), [#350](https://github.com/trymirai/uzu/pull/350), [#411](https://github.com/trymirai/uzu/pull/411), [#473](https://github.com/trymirai/uzu/pull/473), [#547](https://github.com/trymirai/uzu/pull/547), [#564](https://github.com/trymirai/uzu/pull/564), [#905](https://github.com/trymirai/uzu/pull/905) |
| unpolar | **brak**: MXU są tylko w GPU M5 i A19; iOS liczy bez Metalu, a podłogowy MacBook Air M4 ich nie ma (llama.cpp b12110 wyłącza na M4 swoją ścieżkę tensor API) |

**Problem.** MXU to jednostki macierzowe GPU w M5 i A19, dostępne przez Metal 4 i Metal Performance Primitives (MPP, biblioteka operacji tensorowych Metal). Ścieżka sprzed M5 (`simdgroup_matrix` 8×8) z nich nie korzysta. Przy przejściu matmul na DSL w [#213](https://github.com/trymirai/uzu/pull/213) uzu usunęło przejęte z MLX pliki `gemm_nax.h`, `nax.h` i `steel_gemm_nax.metal` i napisało własne kernele. Interpretacja z notatek: kernele NAX w MLX celują w te same jednostki M5.

**Mechanizm.**

1. [#273](https://github.com/trymirai/uzu/pull/273): `gemm_mpp.metal` i `gemm_mpp_core.h` wołają `mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, ..., multiply_accumulate)` z `execution_simdgroup`. Operandy są kładzione do pamięci threadgroup (`PREFETCH_K = 32`), akumulatory są float. Ścieżka działa, gdy `device.supports_mxu()` i typ to f16/bf16; kafelki 64×32 (N < 64), 32×64 (M < 64), inaczej 64×64. Porządek Mortona (Z-order) przy mapowaniu numeru threadgroup na kafelek jest opcjonalny i wyłączony.
2. [#350](https://github.com/trymirai/uzu/pull/350) („remove thread group mem in mpp”): każda simdgroup ładuje fragmenty A i B prosto z pamięci urządzenia do rejestrów (`left_tile.load(left_ptr + offset, ld)`), bez kopii w pamięci threadgroup i bez barier między loaderem a MMA (`mxu_gemm_loop.h`, `mxu_fragment_ops.h`, `fragment.h`).
3. [#411](https://github.com/trymirai/uzu/pull/411): MXU staje się jednym z rdzeni zunifikowanego GEMM ([T1](#t1-jeden-kernel-gemm-prolog-wag-rdzeń-mma-i-transformacja-wyjścia)). Dla M ≥ 256 i N ≥ 128 dochodzi kafelek 128×128 (4×4 simdgroup). Porządek Mortona włącza się, gdy siatka ma co najmniej 2 kafelki w obu wymiarach, a kwadrat o boku potęgi dwójki ma najwyżej 4 razy więcej kafelków niż siatka.
4. [#473](https://github.com/trymirai/uzu/pull/473): wagi kwantyzowane na MXU. `quant_k_loop` dekwantyzuje jedną grupę kwantyzacji wag do pamięci threadgroup, potem MXU mnoży kafelki bf16. Krok K rośnie do 256 (`Tile64x64x256`, `Tile128x128x256`).
5. [#547](https://github.com/trymirai/uzu/pull/547): kafelki `Tile16x32x256_Simdgroups1x1` i `Tile16x128x256_Simdgroups1x4` dla małego M. Kształty typu decode z M ≥ 4 idą z GEMV do tych kafelków (komentarz: „The M4 MXU tile only uses a quarter of its rows; avoid it for wide-N shapes”). [#564](https://github.com/trymirai/uzu/pull/564) dodał tryb relaxed i samo mnożenie przy pierwszym iloczynie („MXU relaxed multiply is slightly faster than multiply_accumulate for pure matmul”); ścieżkę paired multiply usunął [#905](https://github.com/trymirai/uzu/pull/905).

W HEAD reguły są w `gemm/policy.rs` (`mxu_mn_tile`, `mxu_fp_tile`, `mxu_int8_gemm_tile`): N < 64 → 64×32, M < 64 → 32×64, M ≥ 256 i N ≥ 128 → 128×128, poza tym 64×64; dla M < 64 osobne reguły kształtu wybierają kafelki 16×32, 16×128 albo 32×64. `prefer_gemm_over_gemv` w `matmul_metal_kernel.rs` przenosi z GEMV do GEMM przypadki z M ≥ 4. Flagę MXU daje prywatny selektor `supportsMXU` ([T39](#t39-strojenie-per-urządzenie-od-devicetier-i-deviceprofile-do-reguł-z-liczby-rdzeni-i-flagi-mxu)). Aktywacje int8 na MXU opisuje [T14](#t14-kwantyzacja-aktywacji-do-int8-a8w8-a8w4-i-iloczyny-int8-na-mxu), układ wag pod kafelki MXU [T34](#t34-przepakowanie-układu-wag-przy-ładowaniu-kafelki-mxu-i-przeplecione-wiersze).

**Efekt.**

- PR #350 (BF16, criterion, sprzęt niepodany, a MPP działa tylko na układach z MXU), zmiana czasu: „GEMM_MPP/BF16/M[128]K[2048]N[8192]” „[−24.191% −23.971% −23.728%]”, „M[256]K[4096]N[4096]” „[−32.369% −32.130% −31.907%]”, „M[512]K[8192]N[2048]” „[−30.073% −29.932% −29.795%]”.
- #273, #411, #473, #547 i #564 nie podają pomiarów.

**Koszty i ograniczenia.** Ścieżka wymaga Metal 4 z MPP i GPU klasy M5, więc układy M1–M4 potrzebują równoległej ścieżki simdgroup ([T31](#t31-gemm-prefillu-przed-m5-dekwantyzacja-w-f32-lub-half-większy-kafelek-i-wyrównana-kopia-a)) z osobnymi testami i strojeniem. Interpretacja z notatek: ładowanie prosto z pamięci urządzenia działa, bo odczyty fragmentów kolejnych simdgroup trafiają w cache. Kafelki 16-wierszowe wymieniają pracę na threadgroup na większą liczbę threadgroup przy małym M. Krok K 256 wymaga, by K wag kwantyzowanych było jego wielokrotnością (`mxu_is_eligible`).

**Jak przenieść do innych silników.** Na M5 i A19 używać `matmul2d` z MPP z akumulatorami float; fragmenty ładować wprost do rejestrów zamiast przez pamięć threadgroup; trzymać osobną tabelę kafelków dla małego M; porządek Mortona tylko tam, gdzie siatka jest bliska kwadratowi. llama.cpp ma własną ścieżkę tensor API w `mul_mm` od M5 ([raport llama.cpp, T57](ggml-org--llama.cpp.md#t57-metal-4-tensor-api-na-m5-i-a19)).

**Przydatność dla unpolar.** Brak. MXU istnieją tylko w GPU M5 i A19. Na iPhonie (A19) unpolar liczy bez Metalu, bo samo linkowanie Metalu kosztuje 74–76 MB. Podłogowy Mac to MacBook Air M4 bez MXU, a llama.cpp b12110 trzyma tam ścieżkę tensor API wyłączoną. Mac z M5 to opcja na przyszłość, przez ścieżkę llama.cpp (#27461), a nie przez port kerneli uzu.

### T3. Afiniczna kwantyzacja grupowa wag: skala z biasem lub zero-pointem, wariant symetryczny i grupa 16

![T3: Afiniczna kwantyzacja grupowa wag: skala z biasem lub zero-pointem, wariant symetryczny i grupa 16](trymirai--uzu/t3.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`12e103b34623`](https://github.com/trymirai/uzu/commit/12e103b346239a46df1b2933899012a3188cc2f6) wprowadzenie: int4, grupy 64 i 128, kernele `qmv`/`qmm` w stylu MLX, [`8e823266703b`](https://github.com/trymirai/uzu/commit/8e823266703b66bbd0fa8447c5caf1f691ec20e0) rozszerzenie: grupa 32, [`b29d47f75954`](https://github.com/trymirai/uzu/commit/b29d47f75954864cfe1bfcdac1511491389df81f) rozszerzenie: wagi 8-bitowe i kafel 64×64, [`7ade24dfd1f0`](https://github.com/trymirai/uzu/commit/7ade24dfd1f0d79d1bd833cd60d044582996721e) warianty jako prolog wspólnego GEMM, [`43dcba2606cf`](https://github.com/trymirai/uzu/commit/43dcba2606cf087ef6bfbba54baed8cbb2034a0c) rozszerzenie: grupa 16, [`2a6beca8b5e0`](https://github.com/trymirai/uzu/commit/2a6beca8b5e086aabe364d660713bbb712dc6c90) wprowadzenie wariantu symetrycznego, [`6c4fa4f04e83`](https://github.com/trymirai/uzu/commit/6c4fa4f04e8361a0ec0bf0414ea68b552f9c57f1) usunięcie grup 16 i 128 z GEMM i GEMV, [`fbf74e150492`](https://github.com/trymirai/uzu/commit/fbf74e150492a37e8a51c55286dc4bac720250db) usunięcie: 8 bitów tylko symetrycznie, [`1b0eff2c95db`](https://github.com/trymirai/uzu/commit/1b0eff2c95db075984ae0f547587e1092774edd4) poprawka: `BLOCK_K` niezależny od grupy, [`7897d5229e3a`](https://github.com/trymirai/uzu/commit/7897d5229e3a6cd23fcd4f1ec0a7075942e6d1e8) powrót W4 symetrycznego na simdgroup, [`d6560bd82c03`](https://github.com/trymirai/uzu/commit/d6560bd82c03d0f51777ac27e3e8d0812c4648d4) powrót 8-bitowego scale+bias, [`730cb0f2e677`](https://github.com/trymirai/uzu/commit/730cb0f2e677d6c7941d5a9a79067a2c7eead59c) poprawka: korekta W8 scale+bias w FP32 |
| PR | [#25](https://github.com/trymirai/uzu/pull/25), [#29](https://github.com/trymirai/uzu/pull/29), [#95](https://github.com/trymirai/uzu/pull/95), [#432](https://github.com/trymirai/uzu/pull/432), [#455](https://github.com/trymirai/uzu/pull/455), [#456](https://github.com/trymirai/uzu/pull/456), [#905](https://github.com/trymirai/uzu/pull/905), [#909](https://github.com/trymirai/uzu/pull/909), [#1137](https://github.com/trymirai/uzu/pull/1137), [#1218](https://github.com/trymirai/uzu/pull/1218), [#1395](https://github.com/trymirai/uzu/pull/1395), [#1418](https://github.com/trymirai/uzu/pull/1418) |
| unpolar | **brak**: unpolar ma tylko Q8_0, czyli symetryczne 8 bitów w blokach 32 ze skalą f16, odpowiednik symetrycznego W8 g32 z uzu; bias, zero-point i grupa 16 służą wagom 4-bitowym, których zabrania reguła MODEL-04 |

**Problem.** Wagi 4- i 8-bitowe potrzebują skali na grupę kolejnych wag wzdłuż K. Zakres wag w grupie bywa niesymetryczny, więc sama skala marnuje część kodów; dodatkowy bias albo zero-point to naprawia, ale kosztuje bajty i operacje w każdym iloczynie.

**Mechanizm.**

1. Zapis: kody bez znaku spakowane w słowach u32 wzdłuż K (`[N, K·bits/8]`), jedna skala na grupę `group_size` wag w wierszu wyjścia i jeden z trzech wariantów (`QuantizationMethod`): `ScaleBias` (format MLX, w = scale·q + bias), `ScaleZeroPoint` (AWQ, zero-point u8 albo 4-bitowy, bias = −scale·zp liczony na GPU) i od [#456](https://github.com/trymirai/uzu/pull/456) `ScaleSymmetric` (tylko skala, w = scale·(q − 2^(bits−1)), czyli punkt środkowy 8 albo 128).
2. Decode (GEMV): bias wychodzi przed sumę: wynik grupy to scale·Σ(x·q) + Σx·bias, więc żadna waga nie jest dekwantyzowana osobno. W HEAD (`gemv/common/quant_metadata.h`) zero-point albo punkt środkowy siedzi w stałej `origin`, odejmowanej przy dekodowaniu kodu ([T29](#t29-konwersja-int-na-float-przez-mantysę-magic-number-w-iloczynach-kwantyzowanych)), a skala jest mnożona raz na grupę.
3. Prefill (GEMM): loader `dequantize` (`common/quant_unpack.h`) liczy `fma(code, scale, bias)` dla kafla K do pamięci threadgroup, a potem mnoży simdgroup MMA albo MXU ([T2](#t2-gemm-na-jednostkach-macierzowych-m5-mxu-przez-metal-performance-primitives)). [#432](https://github.com/trymirai/uzu/pull/432) zamienił osobne kernele na prolog wag (`ScaleBiasDequant`, `ScaleZeroPointDequant`, potem `ScaleSymmetricDequant`) wspólnego `gemm.metal` ([T1](#t1-jeden-kernel-gemm-prolog-wag-rdzeń-mma-i-transformacja-wyjścia)).
4. Grupy: 64 i 128, potem 32 (#29) i 16 (#455). [#905](https://github.com/trymirai/uzu/pull/905) zmienił w GEMM i GEMV `VARIANTS(GROUP_SIZE, 0, 16, 32, 64, 128)` na `VARIANTS(GROUP_SIZE, 0, 32, 64)`. Po [#1137](https://github.com/trymirai/uzu/pull/1137) `BLOCK_K` w HEAD to 32, 64 albo 128, a 128 tylko dla 2 bitów.
5. Bity w HEAD (`gemm.metal`): zero-point tylko przy 4 bitach, wariant symetryczny przy 8 albo 4 bitach, scale+bias przy 2, 4 i 8. [#909](https://github.com/trymirai/uzu/pull/909) ograniczył 8 bitów do wariantu symetrycznego, [#1395](https://github.com/trymirai/uzu/pull/1395) przywrócił 8-bitowe scale+bias dla „qwen4 s quant”, a [#1418](https://github.com/trymirai/uzu/pull/1418) liczy jego korektę w FP32: „The W8 code offset can round away the stored bias in BF16”.

Interpretacja: 8-bitowe wagi uzu przy grupie 32 ze skalą bf16 zajmują 8,5 bitu na wagę, tyle co Q8_0 (32 bajty kodów i skala f16), a przy grupie 64 8,25 bitu. Różnią się kodami bez znaku z przesunięciem 128, skalą bf16 zamiast f16 i zwykle obrotem RHT wag ([T12](#t12-randomized-hadamard-transform-incoherence-processing-z-fuzją-w-normie-embeddingu-i-epilogu-gemm)).

**Efekt.** Commity formatu nie podają pomiarów. Jedyne porównanie wariantów przy tym samym kształcie jest w tabeli PR #432 (sprzęt niepodany, kolumny „Baseline” i „Unified”): „sb/bf16/gs128/M[32]N[14336]K[4096] | 2799.0 µs | 955.6 µs” oraz „zp/bf16/gs128/M[32]N[14336]K[4096] | 2695.4 µs | 1000.1 µs”. PR #1418 o korekcie FP32: „90 -> 96 temp registers, no spill, similar speed”.

**Koszty i ograniczenia.** Scale+bias kosztuje dwie wartości 16-bitowe na grupę (4 bity, grupa 64: 4,5 bitu na wagę), zero-point bajt albo pół bajtu. Wariant symetryczny nie odwzorowuje zakresu przesuniętego względem zera; uzu opiera go na obrocie RHT. Grupa 16 podwaja narzut skal wobec grupy 32 i po czterech miesiącach zniknęła w #905 („delete unused matmul shapes and variants”). Każdy wariant mnoży warianty kerneli ([T37](#t37-rozmiar-metallib-i-czas-budowania-przycinanie-wariantów-kompresja-i-sharding)).

**Jak przenieść do innych silników.** Bias grupy wyciągnąć przed sumę iloczynów i dodać raz jako Σx·bias; zero-point wliczyć w stałą odejmowaną przy konwersji kodu; rozmiar grupy trzymać jako parametr niezależny od kafla K; warianty bez użytkowników usuwać, jak #905.

**Przydatność dla unpolar.** Brak. Reguła MODEL-04 dopuszcza tylko Q8_0: w = d·q, blok 32, skala f16, bez biasu ([raport llama.cpp, T1](ggml-org--llama.cpp.md#t1-blokowe-formaty-q4_0q8_0-i-kwantyzacja-aktywacji-do-q8_0-w-iloczynach-skalarnych)). To odpowiada symetrycznemu W8 g32 z uzu, do którego uzu sam doszedł w #909. Warianty scale+bias, zero-point i grupa 16 mają sens przy 4 bitach i niżej, a ścieżka CPU ggml mnoży Q8_0 × Q8_0 na int8 bez członu biasu, więc wyciąganie biasu nie ma czego usunąć.

### T4. Zunifikowany GEMV dla decode: jedno źródło dla wag pełnej precyzji i kwantyzowanych oraz tablice strojenia

![T4: Zunifikowany GEMV dla decode: jedno źródło dla wag pełnej precyzji i kwantyzowanych oraz tablice strojenia](trymirai--uzu/t4.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`05b66ff64ab9`](https://github.com/trymirai/uzu/commit/05b66ff64ab9e6fa4643c1ab7080e3432a015558) strojenie: ręcznie rozwinięta pętla 4 wierszy w `qmv_fast_impl`, [`d7e5dbf542c6`](https://github.com/trymirai/uzu/commit/d7e5dbf542c611e3e298ebb300b080f1df214872) strojenie: `QmvFast` z 2 na 8 simdgroup, [`7b2614e86b20`](https://github.com/trymirai/uzu/commit/7b2614e86b20479df73ff66ea9be70d0ceed90b0) wprowadzenie: jeden `gemv.metal` złożony z części, [`44d8451dc993`](https://github.com/trymirai/uzu/commit/44d8451dc993a674f9a27a388f19890287a52b0b) podział źródła wag na pełną precyzję i kwantyzowane, [`6b52bd69dd7a`](https://github.com/trymirai/uzu/commit/6b52bd69dd7a2dd1e425db270ec150b29b4b60b6) tablice per tier urządzenia, [`bd3c8983f5f1`](https://github.com/trymirai/uzu/commit/bd3c8983f5f179066cdf2c24ef794ade4bac8f86) nowe osie strojenia i trasy per układ i kształt, [`ece61cb866bf`](https://github.com/trymirai/uzu/commit/ece61cb866bf8f94b9112bf894045347976abde8) usunięcie tablic: reguła kształtu, [`173d7035f2b2`](https://github.com/trymirai/uzu/commit/173d7035f2b2c44efd0ba709072906a567ff1605) kilka wierszy wejścia na jeden odczyt wagi |
| PR | brak numeru PR, [#280](https://github.com/trymirai/uzu/pull/280), [#446](https://github.com/trymirai/uzu/pull/446), [#516](https://github.com/trymirai/uzu/pull/516), [#529](https://github.com/trymirai/uzu/pull/529), [#741](https://github.com/trymirai/uzu/pull/741), [#1023](https://github.com/trymirai/uzu/pull/1023), [#1344](https://github.com/trymirai/uzu/pull/1344) |
| unpolar | **brak**: unpolar nic nie generuje; mat-vec w prefillu to tylko LM head ostatniej pozycji, który na iPhonie llama.cpp liczy iloczynami int8 Q8_0 na CPU, a GEMV uzu to kernel Metal zamieniający kody na float |

**Problem.** W decode (M = 1) każda macierz wag jest mnożona przez jeden wiersz aktywacji, więc kernel czyta każdą wagę raz i jest ograniczony przepustowością pamięci. Do 2026-06 uzu miało trzy osobne kernele (`gemv` pełnej precyzji, `qmv`, `qmv_fast`), każdy z własnym strojeniem, a weryfikacja speculative decoding potrzebowała jeszcze M od 2 do 8.

**Mechanizm.**

1. Wczesne strojenie: 05b66ff6 rozwija ręcznie pętlę po 4 wierszach wyniku; [#280](https://github.com/trymirai/uzu/pull/280) zwiększa `QmvFast` z 2 do 8 simdgroup (ten sam PR dodał kafelek QMM 64×32×64 i zmienił kernele kopiowania).
2. [#446](https://github.com/trymirai/uzu/pull/446): jeden `gemv.metal` z części `b_source.h` (źródło wag pełnej precyzji albo dekwantyzujące), `epilogue.h` (bias, akumulacja, RHT, [T12](#t12-randomized-hadamard-transform-incoherence-processing-z-fuzją-w-normie-embeddingu-i-epilogu-gemm)), `output_tile.h` i `reduce.h`, ze wspólnymi `qdot.h` i `quant_unpack.h` ([T29](#t29-konwersja-int-na-float-przez-mantysę-magic-number-w-iloczynach-kwantyzowanych)). Wybór w tym commicie: kwantyzowany GEMV dla M < 5, GEMV pełnej precyzji dla M ≤ 8, 8 simdgroup, podział K w threadgroup 1, 2, 4 albo 8 zależnie od N i K. [#516](https://github.com/trymirai/uzu/pull/516) rozdziela źródło wag na `full_precision_b_source.h` i `quantized_b_source.h`.
3. Tablice: [#529](https://github.com/trymirai/uzu/pull/529) wprowadza tiery urządzeń ([T39](#t39-strojenie-per-urządzenie-od-devicetier-i-deviceprofile-do-reguł-z-liczby-rdzeni-i-flagi-mxu)); [#741](https://github.com/trymirai/uzu/pull/741) dodaje osie `GROUP_LANES`, `INPUT_ROW_TILE`, `OUTPUT_ROW_TILE`, `NUM_SIMDGROUPS`, `REDUCTION_LANES` i tablicę tras według układu (M1…M5 Max), bitów, grupy, M oraz dokładnych (N, K) projekcji Qwen3.6-27B.
4. [#1023](https://github.com/trymirai/uzu/pull/1023): „Route batched QMV by batch size only, remove device table”, „Replace the batch-1 GEMV tables with a shape rule”.
5. [#1344](https://github.com/trymirai/uzu/pull/1344): GEMV pełnej precyzji przetwarza w threadgroup `INPUT_ROWS` wierszy wejścia (pierwszy z dzielników 4, 3, 2 liczby M); każdy odczyt wag `float4` jest mnożony przez każdy z tych wierszy.

W HEAD (`gemv/kernel.rs`, `gemv/policy.rs`, `gemv/policy/quantized.rs`) nie ma tablic urządzeń. GEMV pełnej precyzji obsługuje M ≤ `GEMV_MAX_BATCH` = 8 na 8 simdgroup z podziałem K z `preferred_fp_k_split`. Kwantyzowany GEMV działa tylko dla wejścia i wyjścia bf16 oraz M ≤ 4 (M ≤ 8 tylko przy N ≤ 64), z kafelkiem 8 simdgroup × 4 wiersze. Kody wag są zamieniane na float w rejestrach i mnożone przez FMA w FP32, bez iloczynów int8. Na układach MXU z wagami W8 w układzie `MxuTiled` działa szybka ścieżka dla M = 1, gdy N ≥ 32 · `gpu_core_count` i K ≥ 2048 ([T34](#t34-przepakowanie-układu-wag-przy-ładowaniu-kafelki-mxu-i-przeplecione-wiersze)). Batched GEMV dla M 2–8 opisuje [T30](#t30-mnożenie-dla-małego-m-kafelek-bm8-batched-gemv-i-rdzeń-small-batch-przed-m5).

**Efekt.**

- PR #280 (generowanie / prefill, sprzęt niepodany): „Qwen3-0.6B | +2.4% | +2.9%”, „Qwen3-4B-MLX-8bit | +17.8% | +10.8%”, „LFM2-1.2B | +10.5% | +26.3%”; PR zmienia też kafelek QMM i kernele kopiowania.
- Commit 6b52bd69 (#529): „e2e: gemma4-e2b-4bit +1.3..2.0% per chip, qwen3.5-4B +6.2%, Llama-3.2-1B bf16 +22.9% (M5 Max); no regressions”.
- Commit bd3c8983 (#741), po przeniesieniu części parametrów do function constants: „No perf difference on M5 and M1”, metallib GEMV „22.76 MB → 14.68 MB”, „Functions: 1,559 → 422”.
- PR #1344 (forward passes/s i tok/s, model i sprzęt niepodane): „main | 63.8 | 222.2”, „this PR | 67.8 (+6.3%) | 237.4 (+6.8%)”.
- #446 ma tylko załączone logi per układ, bez liczb w tekście; 05b66ff6 i #1023 nie podają pomiarów.

**Koszty i ograniczenia.** Jeden kernel z dziewięcioma osiami wariantów to dużo funkcji w metallib (#529: „Added 3.69MB from this branch”, [T37](#t37-rozmiar-metallib-i-czas-budowania-przycinanie-wariantów-kompresja-i-sharding)). Tablice dopasowane do nazw układów i kształtów jednego modelu zostały usunięte na rzecz reguły kształtu. Dekwantyzacja do float przy M = 1 oznacza, że nawet na układach z MXU decode nie używa iloczynów int8.

**Jak przenieść do innych silników.** Jedno źródło GEMV z wymiennym źródłem wag (pełna precyzja albo dekwantyzacja w rejestrach) i epilogiem z flag. Kafelek opisują cztery liczby: simdgroup na threadgroup, wiersze wyniku na simdgroup, wiersze wejścia na threadgroup i podział K. Przy M > 1 każdą wczytaną wagę mnożyć przez wszystkie wiersze wejścia. Prosta reguła kształtu jest trwalsza niż tablice per układ.

**Przydatność dla unpolar.** Brak. unpolar nic nie generuje, więc decode nie istnieje. W prefillu mat-vec pojawia się tylko w LM head na ostatniej pozycji i w ogonach po jednym tokenie. Na iPhonie liczy go CPU llama.cpp iloczynami Q8_0 × Q8_0 z aktywacją kwantyzowaną do Q8_0 ([raport llama.cpp, T1](ggml-org--llama.cpp.md#t1-blokowe-formaty-q4_0q8_0-i-kwantyzacja-aktywacji-do-q8_0-w-iloczynach-skalarnych)), czyli na liczbach całkowitych, podczas gdy GEMV uzu zamienia kody na float na GPU. Na Macu ten jeden wiersz liczy mat-vec Metal llama.cpp ([raport llama.cpp, T51](ggml-org--llama.cpp.md#t51-mnożenia-macierzy-na-metalu-simdgroup-mul_mm-few-row-mma-mat-vec-i-kernele-q8_0)), raz na pytanie.

### T5. Chunked prefill Gated DeltaNet w postaci WY/UT na jednostkach macierzowych

![T5: Chunked prefill Gated DeltaNet w postaci WY/UT na jednostkach macierzowych](trymirai--uzu/t5.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`6597e3beb7f7`](https://github.com/trymirai/uzu/commit/6597e3beb7f71c1010410bd85121b60c759516aa) wprowadzenie: 6 dispatchy, tylko MXU, próg 256 tokenów, [`ce6298cb7be8`](https://github.com/trymirai/uzu/commit/ce6298cb7be85667add47eb9dd198473f4528b91) strojenie: pełny chunk bez sprawdzania granic, [`e744e7cf4dc5`](https://github.com/trymirai/uzu/commit/e744e7cf4dc52e14f127d201aa04d24efb07a0c7) jeden kernel precompute, 6 → 3 dispatche, [`65cd1cdcf2de`](https://github.com/trymirai/uzu/commit/65cd1cdcf2dec7d517ac60e6aa8ff688d063567d) port Vulkan, [`254d51d52590`](https://github.com/trymirai/uzu/commit/254d51d52590d1c393bc58d034143d12f6aeb25c) strojenie pętli stanu, [`6fbfa8ab5cf9`](https://github.com/trymirai/uzu/commit/6fbfa8ab5cf97dbf5dc7e1d604bf3248a8ebc789) próg Vulkan 256 → 64, [`58db7cb86239`](https://github.com/trymirai/uzu/commit/58db7cb8623925ea49fb854aa3e8a7355e6e1f91) próg Metal 256 → 96 |
| PR | [#589](https://github.com/trymirai/uzu/pull/589), [#893](https://github.com/trymirai/uzu/pull/893), [#978](https://github.com/trymirai/uzu/pull/978), [#1185](https://github.com/trymirai/uzu/pull/1185), [#1233](https://github.com/trymirai/uzu/pull/1233), [#1337](https://github.com/trymirai/uzu/pull/1337), [#1402](https://github.com/trymirai/uzu/pull/1402) |
| unpolar | **wysoka**: algorytm WY/UT nie zależy od Metalu i może zastąpić w opie CPU `GATED_DELTA_NET` llama.cpp (18 z 24 warstw `qwen35`) szeregową pętlę po tokenach mnożeniami macierzy; uzu mierzy zysk tylko na MXU (M5), więc zysk na CPU A19 trzeba zmierzyć |

**Problem.** Reguła delta Gated DeltaNet zmienia stan 128 × 128 każdej głowy po każdym tokenie. Kernel szeregowy ([T20](#t20-rekurencja-gated-deltanet-ze-stanem-w-rejestrach-prefill-token-po-tokenie-i-fused-krok-decode)) liczy prefill jako ciąg operacji macierz-wektor: czas rośnie liniowo z liczbą tokenów, a MXU (jednostki macierzowe GPU w M5 i A19, dostępne przez Metal 4 i Metal Performance Primitives) stoją.

**Mechanizm.** HEAD: `backends/metal/kernel/gdn/chunked/{mod.rs,precompute.metal,output_and_state.metal}` i `gdn/common/{gram.h,tri_inv.h}`. Chunk ma 64 tokeny, blok trójkątny 16, wycinek wartości 32. Trzy dispatche:

1. `DeltaNetPrefillPrep` z `write_log_decay = true`: normy L2 q i k, β = sigmoid, logarytm zaniku zamiast zaniku.
2. `DeltaNetChunkedPrecompute`, wszystkie chunki równolegle (siatka chunki × głowy k): `g` = suma prefiksowa log-zaniku w chunku; Gramy K·Kᵀ i Q·Kᵀ na fragmentach simdgroup, wspólne dla do 4 głów v z grupy; `qk_scaled[r,c] = exp(g_r − g_c)·(QKᵀ)[r,c]` dla c ≤ r; `A[r,c] = β_r·exp(g_r − g_c)·(KKᵀ)[r,c]` dla c < r; `T = (I + A)⁻¹` przez podstawianie w przód na blokach 16 × 16, zapis T w bf16.
3. `DeltaNetChunkedOutputAndState` (`USE_MXU = true`), siatka głowy v × ⌈Dv/32⌉: wycinek Sᵀ (128 × 32 f32, 16 KiB) w pamięci threadgroup, chunki po kolei: `R = β ⊙ (V − e^g ⊙ K·Sᵀ)`, `Vnew = T·R`, `out = e^g ⊙ Q·Sᵀ + qk_scaled·Vnew`, `Sᵀ ← e^{g_last}·Sᵀ + (e^{g_last − g} ⊙ K)ᵀ·Vnew`.

Interpretacja (za notatkami): to standardowa postać WY/UT reguły delta; macierz T zamienia 64 kolejnych aktualizacji rzędu 1 w iloczyny macierzy, a szeregowa zależność zostaje tylko między chunkami.

`MetalDeltaNetChunkedPrefill::new` zwraca `None` bez `context.supports_mxu`, dla modeli F16 i dla `groups_per_head > 4`; `should_use` wymaga co najmniej 96 tokenów. Krótsze sufiksy i GPU sprzed M5 liczą kernel szeregowy. CPU uzu ma `type DeltaNetChunkedPrefill = Unsupported<Cpu>`. Pierwsza wersja liczyła precompute czterema kernelami i od początku działała tylko na MXU („fix dispatching, only for MXU/M5 and beyond”); #978 złączył te kernele w jeden. Vulkan ma port z progiem 64 tokenów.

**Efekt.**

- PR #1402 („mxu devices”, model niepodany), szeregowo wobec chunked: „96 | 349 µs | 260 µs”, „128 | 464 µs | 261 µs”, „191 | 689 µs | 355 µs”.
- PR #978: „Scan: per-row `beta` / `exp(g)` / `exp(g_last - g)` computed once per row, not per element. 386 → 315 µs”, „Precompute: ... 6 → 3 dispatches. 101 → 78 µs”, „E2E (M5 Max, Qwen3.8-27B-M): prefill −2.6 % @30k, −3.5 % @102k” (razem ze zmianą konwolucji z [T21](#t21-causal-conv1d-w-prefillu-gated-deltanet-pakowanie-brzegów-i-równoległy-skan-kafelków)).

Pomiarów na GPU sprzed M5, na Vulkanie i na CPU nie ma.

**Koszty i ograniczenia.** Na Metalu tylko M5. Scratch `qk` (f32) i `T` (bf16) o kształcie [chunki, Hv, 64, 64]; T zaokrąglone do bf16. Poniżej 96 tokenów stały koszt trzech dispatchy i szeregowej pętli po chunkach przegrywa z kernelem szeregowym. Interpretacja: przy D = 128 i chunku 64 obie formy robią na chunk i głowę podobną pracę: ok. 4,2 mln operacji szeregowo (3 iloczyny i skalowanie na element stanu i token) i ok. 4,5 mln w chunked. Zysk daje kształt (mnożenia 64 × 128 × 128, stan czytany raz na chunk), nie mniej operacji.

**Jak przenieść do innych silników.** Algorytm (kroki 1–3, precompute niezależny między chunkami) nie zależy od GPU. Specyficzne dla Metalu są fragmenty MXU i simdgroup, kafel Sᵀ w pamięci threadgroup, T w bf16, podział na trzy dispatche i próg 96 wynikający z ich kosztu.

**Przydatność dla unpolar.** Wysoka. W b12110 `ggml_compute_forward_gated_delta_net_one_chunk` (`ggml-cpu/ops.cpp`) liczy każdy token osobno: cztery przejścia po stanie głowy (64 KiB): skalowanie, 128 iloczynów S·k, 128 aktualizacji i 128 iloczynów S·q; 16 głów na 4 wątki, bez GEMM i BLAS ([raport llama.cpp, T43](ggml-org--llama.cpp.md#t43-fused-gated_delta_net-jeden-op-na-warstwę-gated-deltanet-zamiast-podgrafu)). Przenosi się sam algorytm: w tym opie pętlę po tokenach zastępuje pętla po blokach 64 tokenów, a iloczyny K·Sᵀ, Q·Sᵀ, T·R, `qk_scaled`·Vnew i aktualizację stanu liczy mikrokernel NEON albo `cblas_sgemm` z Accelerate. Interpretacja: na CPU nie trzeba trzymać `qk` i T dla wszystkich chunków; wystarczy scratch wątku na jeden chunk, a T zostaje w F32. Kolejność sumowania się zmienia, więc odczyty trzeba sprawdzić. Mac nie zyskuje wprost: kernel uzu wymaga MXU, których M4 nie ma. Kroki (karta O08):

1. Na iPhone Air zmierzyć profilem per op udział `GATED_DELTA_NET` w ms na element, osobno dla prefillu elementu i pytania.
2. Najtańszy test: w b12110 ustawić `fused_gdn_ch = false` (`llama-context.cpp:349`), co włącza martwą dziś ścieżkę `build_delta_net_chunking` (bloki 64 tokenów jako mnożenia macierzy przez BLAS). Trzy świeże procesy: ms na element, pik `phys_footprint`, odczyty w granicy 0,01 od stockowego b12110.
3. Jeśli forma blokowa wygrywa czasem, ale przegrywa pamięcią: napisać wariant chunked wewnątrz opu CPU według kroków 1–3 (karta O12) i zmierzyć to samo dla `n_ubatch` 64 i 128.

### T6. Grupowany kernel attention z fuzją GQA dla krótkich sufiksów

![T6: Grupowany kernel attention z fuzją GQA dla krótkich sufiksów](trymirai--uzu/t6.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`6a537c5ad2c2`](https://github.com/trymirai/uzu/commit/6a537c5ad2c27151bf66200dcb38e75f290cb01a) poprzednik: two-pass decode świadomy GQA, [`8af3f886d60e`](https://github.com/trymirai/uzu/commit/8af3f886d60e874f72f4d76627e4dfcb4e632047) wprowadzenie `AttentionGemmGrouped` na MXU, [`74f5d52a0a51`](https://github.com/trymirai/uzu/commit/74f5d52a0a510a47e798037e9e2437c322aaec9c) strojenie: sufiksy 2–15, [`fba8c21aa232`](https://github.com/trymirai/uzu/commit/fba8c21aa2321ffd83a0b1004421cdddcdf71808) strojenie: maski trie przy każdej długości KV, [`72286062d735`](https://github.com/trymirai/uzu/commit/72286062d7356a69e14d9513f44d38c38bb160f6) rozszerzenie: wariant na INT8 KV, [`2c16e96796de`](https://github.com/trymirai/uzu/commit/2c16e96796de84abccf5ade4ef295f464d2b2a87) strojenie: bez progu długości KV, [`2968097ab20c`](https://github.com/trymirai/uzu/commit/2968097ab20c66acbf1797b292c29bf18f71882c) rozszerzenie na GPU przed M5, [`0b2a36633670`](https://github.com/trymirai/uzu/commit/0b2a3663367002625a488c0f7dba3529d51c18ee) konsolidacja w `AttentionMatrix` i staging INT8 w half |
| PR | [#317](https://github.com/trymirai/uzu/pull/317), [#765](https://github.com/trymirai/uzu/pull/765), [#879](https://github.com/trymirai/uzu/pull/879), [#908](https://github.com/trymirai/uzu/pull/908), [#943](https://github.com/trymirai/uzu/pull/943), [#973](https://github.com/trymirai/uzu/pull/973), [#979](https://github.com/trymirai/uzu/pull/979), [#1059](https://github.com/trymirai/uzu/pull/1059) |
| unpolar | **częściowa**: w b12110 FA czyta K/V osobno dla każdej głowy Q na Metalu i w ścieżce CPU `one_chunk` (pytania poniżej 64 tokenów), ale uzu mierzy zyski tylko przy decode, weryfikacji i KV od 16k |

**Problem.** Przy GQA (grouped-query attention: kilka głów Q dzieli jedną głowę K/V) kernel organizowany po głowach Q czyta K/V grupy tyle razy, ile głów Q ją dzieli. W decode i weryfikacji speculative decoding sufiks ma 1–64 wierszy, więc kafel jednej głowy jest prawie pusty, a odczyt K/V dominuje.

**Mechanizm.**

1. [#317](https://github.com/trymirai/uzu/pull/317): w two-pass decode jedna simdgroup liczy jedną głowę Q, a 8 simdgroup threadgroupu dzieli głowę KV („Simdgroups sharing a KV head benefit from L1 cache”).
2. [#765](https://github.com/trymirai/uzu/pull/765): `AttentionGemmGrouped` układa dla każdej głowy KV `gqa_factor` głów Q × `q_len` pozycji jako `grouped_rows` jednego kafla GEMM: „GQA heads share one KV read per group”. Fragmenty MXU (jednostki macierzowe GPU w M5 i A19), `BK = 32`, wymiar głowy dzielony na plastry po 64. Split-KV z osobnym kernelem combine ([T26](#t26-polityka-split-kv-i-rozmiaru-kafelków-attention-według-zajętości-gpu)). Trasa: BF16, head_dim 128/256, tylko MXU; `kv_length >= 1024` i sufiks 16..64 albo head_dim 256, causal, sufiks 65..1024.
3. Poszerzanie trasy: [#879](https://github.com/trymirai/uzu/pull/879) obniżył `GEMM_GROUPED_DECODE_SUFFIX_MIN` z 16 do 2; [#908](https://github.com/trymirai/uzu/pull/908) kieruje tu maski trie przy każdej długości KV („Trie (tree-structured) attention is fastest on the grouped kernel at any KV length.”, [T7](#t7-weryfikacja-drzewa-draftów-w-jednym-przebiegu-modelu-docelowego)); [#943](https://github.com/trymirai/uzu/pull/943) dodał wariant na INT8 KV („Pack the GQA query rows for 1-4 row suffixes”); [#973](https://github.com/trymirai/uzu/pull/973) usunął `GEMM_GROUPED_MIN_KV_LENGTH = 1024`.
4. [#979](https://github.com/trymirai/uzu/pull/979): kernel szablonowany przez `USE_MXU`; przed M5 `SimdgroupFragmentOps` i `BK = 16`, z trasą tylko dla długiego KV (sufiks 1/2/4 od 16 384 kluczy, prefill 512/1024 od 30 720 albo 61 440).
5. [#1059](https://github.com/trymirai/uzu/pull/1059): kernele single-pass, two-pass, gemm i gemm_grouped usunięte; zostały `matrix.metal` i `vector.metal`. Przed M5 kafle INT8 K/V idą do pamięci threadgroup jako half („fold K/V/Q scales into half staging”).

W HEAD `AttentionMetalKernel::encode` (`backends/metal/kernel/attention/mod.rs`) zawsze liczy `grouped_rows = gqa_factor * suffix_length`; przed M5 przy `grouped_rows <= 4` działa `AttentionVector`.

**Efekt.**

- PR #879, „M5 MAX”: „Suffix 2: 1.3× at 16k KV; 1.5× at 61k; 2.0× at 102k.”, „Suffix 8: 4.0× at 16k KV; 5.8× at 61k; 7.7× at 102k.”, „Suffix 15: 5.8× at 16k KV; 8.5× at 61k; 10.9× at 102k”.
- Commit #973 (M5 według tytułu): „route short kv to grouped, 2-3x faster”.
- PR #908 (sprzęt nienazwany): „2.5x kernel wise”, „~1% e2e”.
- PR #979 (GPU przed M5, układ nienazwany): „3-12% faster kernel wise”.
- #1069 w #1059: „Attention -15 to -17 % on M1/M2, -8 to -12 % on M3/M4; 64k prefill -4.9 % on M2 Pro.”

**Koszty i ograniczenia.** Trasa stała na tablicach mierzonych per układ („TODO: validate this table per chip (M1-M5)” w #765). Wiersze grupy są dopełniane do wielokrotności wierszy kafla, więc część kafla liczy puste wiersze. Kernel jest tylko dla BF16 i Metalu.

**Jak przenieść do innych silników.** W kernelu FlashAttention indeksować wiersze kafla parą (głowa Q w grupie, pozycja), a nie samą pozycją jednej głowy: jeden kafel K/V obsługuje wtedy wszystkie głowy grupy, a decode jednego tokenu ma `gqa_factor` wierszy zamiast jednego. llama.cpp robi to na CUDA (#12014, [raport llama.cpp, T26](ggml-org--llama.cpp.md#t26-kernele-flashattention-na-cuda-vec-tile-i-mma-pakowanie-gqa-i-odczyt-kwantyzowanego-kv)); na Metalu w b12110 threadgroup liczy blok wierszy jednej głowy Q i czyta K/V głowy `ikv2 = iq2/(ne02/ne_12_2)` (`fa_common.metal`).

**Przydatność dla unpolar.** Częściowa. unpolar nie dekoduje, a zmierzone przypadki uzu (sufiksy 2–64, KV od 16k) nie pokrywają promptów do ok. 1 000 tokenów. Na iOS ubatch od 64 tokenów idzie przez `ggml_compute_forward_flash_attn_ext_tiled` (kafel 64 wierszy jednej głowy, kafle K i V konwertowane do F32). Interpretacja: ta konwersja to ok. 1/64 pracy QKᵀ, więc pakowanie głów niewiele tu zmieni. Pytanie krótsze niż 64 tokeny (38–60 po angielsku) liczy `ggml_compute_forward_flash_attn_ext_f16_one_chunk`, osobno dla każdej pary (wiersz, głowa), z osobnym przejściem po K/V; tam grupowanie GQA mogłoby skrócić pytanie, ale udziału FA w jego czasie nikt nie zmierzył. Kroki:

1. Na iPhone Air (build CPU) i MacBooku Air M4 (build Metal) zmierzyć udział węzłów `FLASH_ATTN_EXT` w czasie elementu w profilu per op, osobno dla prefillu stanu (957 tokenów) i pytania (38–80 tokenów).
2. Tylko tam, gdzie udział przekracza 5% (próg roboczy): w kopii b12110 (karta O12) dodać grupowanie wierszy GQA, na CPU w ścieżce `one_chunk` (wiersze wszystkich głów Q jednej głowy KV na jednym przejściu po K/V), na Metalu w `kernel_flash_attn_ext`. Zmierzyć trzy świeże procesy na danym urządzeniu: ms na element, pik `phys_footprint` i odczyty w granicy 0,01 od stockowego b12110 tej platformy.

### T7. Weryfikacja drzewa draftów w jednym przebiegu modelu docelowego

![T7: Weryfikacja drzewa draftów w jednym przebiegu modelu docelowego](trymirai--uzu/t7.svg)

| | |
| --- | --- |
| Kategoria | `speculative-decoding` |
| Commity | [`fcfdfa2ba3aa`](https://github.com/trymirai/uzu/commit/fcfdfa2ba3aa3306b71eca6b5ee4a05c8fe28610) wprowadzenie: `TrieNode`, linearyzacja DFS i akceptacja ścieżki zamiast modułu `linearizer/`, [`762cba252694`](https://github.com/trymirai/uzu/commit/762cba25269434dbf58c0834231fa28092c1ac2b) rozszerzenie: weryfikacja drzew DFlash w pętli strumienia (32 wiersze), [`fba8c21aa232`](https://github.com/trymirai/uzu/commit/fba8c21aa2321ffd83a0b1004421cdddcdf71808) strojenie: maska `Trie` zawsze na grouped kernelu attention, [`52eed7da2718`](https://github.com/trymirai/uzu/commit/52eed7da27185ac8fe22bce0882cd1c88260e0fb) zmiana: drzewo budowane i zużywane po stronie GPU |
| PR | [#50](https://github.com/trymirai/uzu/pull/50), [#640](https://github.com/trymirai/uzu/pull/640), [#908](https://github.com/trymirai/uzu/pull/908), [#1080](https://github.com/trymirai/uzu/pull/1080) |
| unpolar | **brak**: unpolar niczego nie generuje, a prompt bez spekulacji idzie w uzu ścieżką `BatchKind::Flat` z maską causal, której ta technika nie zmienia |

**Problem.** Decode przy batchu 1 liczy jeden token na przebieg i jest ograniczony odczytem wag. Łańcuch draftów sprawdza jedną kontynuację; po pierwszej pomyłce reszta łańcucha przepada. Drzewo draftów (kilka wariantów na każdej głębokości) sprawdza wiele kontynuacji naraz, o ile model docelowy policzy je w jednym przebiegu.

**Mechanizm.**

1. Drzewo to trie tokenów. Korzeń to ostatni zatwierdzony token (bonus), więc każdy przebieg daje co najmniej jeden nowy token. W [#50](https://github.com/trymirai/uzu/pull/50) `TrieNode::linearize` spłaszcza drzewo w kolejności DFS, a każdy węzeł niesie głębokość: pozycja RoPE to prefiks + głębokość, rodzeństwo dzieli pozycję. W tej wersji drzewo wypełniało też puste wiersze ostatniego kroku prefillu (`suffix_length = prefill_size - tokens_length`).
2. W HEAD typ GPU `TrieNode {trie_start, trie_end, height, parent}` (`backends/common/gpu_types/trie.rs`) trzyma przedział poddrzewa DFS każdego węzła. Węzeł j jest przodkiem węzła i (albo nim samym), czyli klucz j jest widoczny dla zapytania i, wtedy i tylko wtedy, gdy `trie_start[j] <= i <= trie_end[j]`. Maska `Trie` jest liczona w kernelu attention (Metal: `mask.h`, `matrix_mxu.h`, `matrix_simd.h`, `vector.metal`; Vulkan: `mask.slang`), bez bufora maski ([T45](#t45-maska-attention-liczona-w-kernelu-causal-sliding-window-i-maska-przedziałowa)). Całe drzewo przechodzi jeden przebieg `tree_size` wierszy: 32 w [#640](https://github.com/trymirai/uzu/pull/640), domyślnie 16 w HEAD.
3. `BatchTopology` ma `BatchKind::Trie{nodes, is_flat}`, na którym rozgałęzia się każdy mixer. Warstwy rekurencyjne (GDN, short conv) potrzebują osobnego algorytmu ([T23](#t23-stan-rekurencyjny-w-drzewie-draftów-weryfikacja-gdn-z-maską-przodków-stateadvance-i-shortconv)).
4. Akceptacja: `trie::accept` (`crates/uzu-engine/src/trie.rs`) zaczyna od korzenia, bierze token wylosowany przez model docelowy w danym węźle i schodzi do dziecka z tym tokenem; gdy takiego dziecka nie ma, kończy. Wynik to zaakceptowana ścieżka plus jeden token bonusowy. Ta sama pętla przesuwa gramatykę.
5. Kernel `KVCacheUpdate` (`attention/kv_cache_update.metal`, wołany z `encode_accept`) przenosi KV zaakceptowanych wierszy na ciągłe pozycje cache.
6. [#908](https://github.com/trymirai/uzu/pull/908): `gemm_grouped/policy.rs::should_encode` wybiera grouped kernel dla `MaskKind::Trie` przy każdej długości KV: „Trie (tree-structured) attention is fastest on the grouped kernel at any KV length.” ([T6](#t6-grupowany-kernel-attention-z-fuzją-gqa-dla-krótkich-sufiksów)).
7. [#1080](https://github.com/trymirai/uzu/pull/1080): drzewo jest linearyzowane na GPU ([T10](#t10-budowa-drzewa-draftów-na-gpu-bez-przerwy-na-cpu-między-drafterem-a-weryfikatorem)). Akceptacja zostaje na CPU, które po weryfikacji czyta tokeny wyjściowe i węzły.

**Efekt.**

- PR #908 (sprzęt nie podany): „2.5x kernel wise”, „~1% e2e”.
- Żaden commit ani PR tej grupy nie podaje liczby zaakceptowanych tokenów na krok, acceptance rate ani tokens/s całej spekulacji.

**Koszty i ograniczenia.** Batch weryfikacji rośnie do `tree_size` wierszy. Interpretacja: to jest tanie tylko dopóki matmule zachowują się jak GEMV; uzu ma do tego batched GEMV do 8 wierszy ([T30](#t30-mnożenie-dla-małego-m-kafelek-bm8-batched-gemv-i-rdzeń-small-batch-przed-m5)). Akceptacja na CPU wymusza readback w każdym kroku. Rodzeństwo na tej samej pozycji wymaga pozycji RoPE per wiersz, a warstwy ze stanem wymagają osobnego algorytmu dla drzewa.

**Jak przenieść do innych silników.** Zapisać drzewo w kolejności DFS z przedziałem poddrzewa w każdym węźle: test przodka to jedno porównanie, więc maskę można liczyć w kernelu albo wypełnić nią istniejący bufor maski. Pozycja = prefiks + głębokość, akceptacja = przejście od korzenia po tokenach wylosowanych przez model docelowy, a po akceptacji przeniesienie KV ścieżki na ciągłe pozycje.

**Przydatność dla unpolar.** Brak. unpolar nie generuje tokenów: liczy prefill elementu i pytania, a potem softmax float32 po logitach kodów opcji na ostatniej pozycji, więc nie ma czego weryfikować. Nawet w uzu prompt bez spekulacji używa `BatchKind::Flat` i maski causal, a więc tej samej ścieżki co bez drzewa. Najbliższa obciążeniu unpolar ścieżka uzu to [T18](#t18-decision-models-klasyfikacja-w-jednym-przebiegu-z-readoutem-tylko-dla-kodów-odpowiedzi).

### T8. DFlash: blokowy drafter i obcięcie jego prefillu oraz readoutu

![T8: DFlash: blokowy drafter i obcięcie jego prefillu oraz readoutu](trymirai--uzu/t8.svg)

| | |
| --- | --- |
| Kategoria | `speculative-decoding` |
| Commity | [`179307cda1c7`](https://github.com/trymirai/uzu/commit/179307cda1c7272ad820568910be4c1ca067d62f) wprowadzenie: ładowanie modelu `DFlashDraft`, [`1d20de0558f8`](https://github.com/trymirai/uzu/commit/1d20de0558f85c884b27c9d98b1646ca14688658) wprowadzenie: forward draftu (`append_state`, `encode_block`), [`1841da81559e`](https://github.com/trymirai/uzu/commit/1841da81559e28b30f969206a1ce4b26e7687b2e) `DFlashTfm`: cechy modelu docelowego i readout F32, [`762cba252694`](https://github.com/trymirai/uzu/commit/762cba25269434dbf58c0834231fa28092c1ac2b) integracja ze strumieniem, usunięcie spekulatorów n-gram, [`ae053c440cbd`](https://github.com/trymirai/uzu/commit/ae053c440cbdae8e21d7abf79a1beee544a0176c) rozszerzenie: łańcuch `Argmax` bez Weavera, [`47c67a4fca38`](https://github.com/trymirai/uzu/commit/47c67a4fca385d9545aa2b79b440023c0e8dedb7) drafter z causal sliding window, [`c36dc5b13c66`](https://github.com/trymirai/uzu/commit/c36dc5b13c667516a483dc12e0b91d284cda4980) strojenie: 16 wierszy bez Weavera, [`de0e0987b2ee`](https://github.com/trymirai/uzu/commit/de0e0987b2ee11b422f47dd75be80cefe1df026e) DFlash v2 (`SeparableCausalConv`), [`5df819608277`](https://github.com/trymirai/uzu/commit/5df81960827797905b528d72bc461409e208dea0) logity BF16 zamiast readoutu F32, [`0f6405cc3b50`](https://github.com/trymirai/uzu/commit/0f6405cc3b50b1ef8c0eea5ce148d0fb9460c801) prefiks słownika draftu, [`b9a96d091649`](https://github.com/trymirai/uzu/commit/b9a96d091649ea78852bc7667a3faac0c53cd8ca) wcześniejsze wysłanie draftu, [`8ca4f1a6e805`](https://github.com/trymirai/uzu/commit/8ca4f1a6e8056529851386f9a267186740401aa0) prefill draftu: jeden gather cech i pominięcie wierszy poza oknem |
| PR | [#588](https://github.com/trymirai/uzu/pull/588), [#621](https://github.com/trymirai/uzu/pull/621), [#625](https://github.com/trymirai/uzu/pull/625), [#640](https://github.com/trymirai/uzu/pull/640), [#696](https://github.com/trymirai/uzu/pull/696), [#709](https://github.com/trymirai/uzu/pull/709), [#711](https://github.com/trymirai/uzu/pull/711), [#814](https://github.com/trymirai/uzu/pull/814), [#859](https://github.com/trymirai/uzu/pull/859), [#1008](https://github.com/trymirai/uzu/pull/1008), [#1229](https://github.com/trymirai/uzu/pull/1229), [#1313](https://github.com/trymirai/uzu/pull/1313) |
| unpolar | **brak**: to drafter dla speculative decoding, a unpolar niczego nie generuje; jedyny związek z prefillem to koszt, który uzu płaci tylko z załadowanym spekulatorem |

**Problem.** Drafter autoregresywny potrzebuje d przebiegów na d tokenów, a każdy mały przebieg jest ograniczony opóźnieniem dispatchy, nie obliczeniami. DFlash przewiduje cały blok pozycji jednym przebiegiem. Sam drafter ma jednak własny prefill (KV kontekstu) i readout po słowniku, które też kosztują.

**Mechanizm.** HEAD: `encodable_block/dflash.rs`, `speculators/dflash_tfm.rs`, `config/dflash.rs`.

1. Drafter to osobny mały transformer (`DFlashDraftConfig`: `block_size`, `mask_token_id`, `target_layer_ids`, `layer_configs`, `vocab_size`). Używa tablicy embeddingów i LM head modelu docelowego.
2. Kontekst: po każdym kroku ukryte stany modelu docelowego z warstw `target_layer_ids` dla zaakceptowanych wierszy są sklejane, przechodzą przez `context_projection` i `context_norm` i trafiają jako K/V do cache każdej warstwy draftu (`append_state`, `encode_accept`). Drafter warunkuje się na cechach modelu docelowego, nie na ponownie czytanych tokenach.
3. Draft: jeden przebieg przez blok `block_size` pozycji; pozycja 0 to token bonusowy, reszta to `mask_token_id`. Attention w bloku nie jest przyczynowa („DFlash attention must be non-causal”, [#621](https://github.com/trymirai/uzu/pull/621)) i widzi KV kontekstu. Interpretacja: to odpowiada opublikowanemu drafterowi DFlash (block diffusion), choć commity nie cytują pracy.
4. Wiersze lookahead idą przez LM head modelu docelowego, a `radix_top_k_small` ([T50](#t50-radix-top-k-na-gpu-dla-puli-kandydatów-i-wyboru-bloków)) robi z nich pule kandydatów na głębokość. Bez Weavera (`Argmax`, [#696](https://github.com/trymirai/uzu/pull/696)) drzewo to łańcuch zachłannych top-1; z Weaverem pule zasilają przeszukiwanie drzewa ([T9](#t9-weaver-drzewo-draftów-z-uczonym-re-rankingiem-confidence-head-i-kształtami-drzewa-per-urządzenie)).
5. Readout: [#859](https://github.com/trymirai/uzu/pull/859) daje logity BF16 i usuwa ścieżkę F32 „widened” z osobnym matmulem i kernelem transformacji logitów. [#1008](https://github.com/trymirai/uzu/pull/1008) liczy logity tylko dla pierwszych `draft_config.vocab_size` wierszy embeddingu, a GEMV obsługuje „Tiled weights permute rows within each physical group of 32”. Interpretacja: to ma sens przy słowniku posortowanym według częstości przez konwerter (lalamo).
6. Prefill draftu ([#1313](https://github.com/trymirai/uzu/pull/1313)): `num_tokens × layers` wywołań `encode_copy` zastąpił jeden gather `InputEmbeddingLookupKernel` (`gather_accepted_features`), KV jest dopisywane z krokiem wiersza, a `AttentionState::skip` pomija wiersze starsze niż okno draftu (warstwy SWA od [#709](https://github.com/trymirai/uzu/pull/709)).
7. [#1229](https://github.com/trymirai/uzu/pull/1229): draft idzie jako osobny command buffer, zanim CPU zakoduje rundy Weavera ([T10](#t10-budowa-drzewa-draftów-na-gpu-bez-przerwy-na-cpu-między-drafterem-a-weryfikatorem)).

**Efekt.**

- PR #1313 (sprzęt i model nie podane): „4k prefill overhead: 28 → 12 ms”; „Speculator prefill cost: 4k prompt: 7.5 → 3.6 ms; 8k prompt: 20.5 → 6.0 ms”; „End-to-end prefill: 4k prompt: −3.9 ms (−0.6 %); 8k prompt: −14.5 ms (−1.2 %); 1k prompt: unchanged”; „Draft prefill skips chunks older than its 2048-token window. In-window K/V stays bit-identical.”
- PR #1229: „Helps small models (benched 9b dash) to overlap gpu dflash with cpu encoding weaver rounds”, bez liczby.
- Pozostałe commity, w tym #859 i #1008, nie podają pomiarów; żaden nie podaje akceptacji.

**Koszty i ograniczenia.** Interpretacja: pozycje bloku są przewidywane niezależnie od tokenów zgadniętych wcześniej w bloku; to naprawia dopiero Weaver. Każdy model docelowy potrzebuje wytrenowanego draftu i przechwytywania cech. Interpretacja: prefiks słownika wyklucza tokeny spoza pierwszych N id, a logity BF16 tracą precyzję rankingu. KV draftu rośnie z kontekstem, o ile drafter nie ma okna.

**Jak przenieść do innych silników.** Drafter blokowy na cechach modelu docelowego, a przy nim tanie obcięcia: jeden gather cech zamiast kopii na token i warstwę, pomijanie prefillu draftu poza jego oknem, readout tylko po prefiksie słownika posortowanego według częstości, logity BF16 dla top-k. Narzut prefillu mierzyć osobno, jak w #1313.

**Przydatność dla unpolar.** Brak. unpolar nie generuje tokenów, więc drafter nie ma czego proponować. W uzu załadowany spekulator dokłada własny prefill do każdego promptu (#1313: 28 → 12 ms przy 4k); unpolar nie ładuje draftu, więc tego kosztu nie płaci. Pomysł readoutu po części słownika unpolar już stosuje: słownik przycięty do 40 000 tokenów na iOS i softmax tylko po kodach opcji ([T18](#t18-decision-models-klasyfikacja-w-jednym-przebiegu-z-readoutem-tylko-dla-kodów-odpowiedzi)).

### T9. Weaver: drzewo draftów z uczonym re-rankingiem, confidence head i kształtami drzewa per urządzenie

![T9: Weaver: drzewo draftów z uczonym re-rankingiem, confidence head i kształtami drzewa per urządzenie](trymirai--uzu/t9.svg)

| | |
| --- | --- |
| Kategoria | `speculative-decoding` |
| Commity | [`5ebe4e9c9336`](https://github.com/trymirai/uzu/commit/5ebe4e9c9336bad8328981e19abbb61dc3bd08a3) `AttentionLastQuery`: prefiks, przodkowie i zapis KV węzła w jednym kernelu, [`0d7768e51725`](https://github.com/trymirai/uzu/commit/0d7768e51725db1e8ed513fdc85e64aeb6f96a87) wprowadzenie: forward Weavera i sparse readout, [`1841da81559e`](https://github.com/trymirai/uzu/commit/1841da81559e28b30f969206a1ce4b26e7687b2e) pętla best-first na CPU, [`50fbd82b772a`](https://github.com/trymirai/uzu/commit/50fbd82b772a576775b19ff379e7951b4cd86deb) strojenie: cache tylko KV, mniej dispatchy, [`780d4901cbdb`](https://github.com/trymirai/uzu/commit/780d4901cbdbaed176cdf2cd08b62b4d9c37f2b8) strojenie: bez ostatniej rundy, [`abd5e696b5fe`](https://github.com/trymirai/uzu/commit/abd5e696b5fe8dd52e1fe4a0fc03844e795c870a) SwiGLU i RoPE w ancestor attention, [`3deb0224b7de`](https://github.com/trymirai/uzu/commit/3deb0224b7de268b5d89d0233d46248cb1f96250) `rounds` niezależne od głębokości, [`ff43a2a17c2a`](https://github.com/trymirai/uzu/commit/ff43a2a17c2a3c501804cf7d8fa2333c7c2f9ecb) kształty drzewa per urządzenie, [`bd374af56722`](https://github.com/trymirai/uzu/commit/bd374af567221e281538de47987ce35429f91376) trasy qmv dla linearów Weavera, [`e632c2cac50a`](https://github.com/trymirai/uzu/commit/e632c2cac50ae2cb00856fe3b20ff69024224c39) fuzja `insert_children` w `top_children`, [`13b138ebaa94`](https://github.com/trymirai/uzu/commit/13b138ebaa943ad4175dd8b07c68fd1447f4da6b) fuzja w `WeaverSelect`, [`9297d126f3b4`](https://github.com/trymirai/uzu/commit/9297d126f3b46ba07d003684b25b8e4f4e0dae70) wprowadzenie confidence head, [`e1ef23e3dfd8`](https://github.com/trymirai/uzu/commit/e1ef23e3dfd8567a050d0bb3d3c798792b5299af) szybsza ancestor attention na KV INT8, [`d75674373ff7`](https://github.com/trymirai/uzu/commit/d75674373ff721e98c8650c0368cc68f2f45304b) strojenie kerneli confidence head |
| PR | [#618](https://github.com/trymirai/uzu/pull/618), [#624](https://github.com/trymirai/uzu/pull/624), [#625](https://github.com/trymirai/uzu/pull/625), [#637](https://github.com/trymirai/uzu/pull/637), [#658](https://github.com/trymirai/uzu/pull/658), [#685](https://github.com/trymirai/uzu/pull/685), [#736](https://github.com/trymirai/uzu/pull/736), [#763](https://github.com/trymirai/uzu/pull/763), [#927](https://github.com/trymirai/uzu/pull/927), [#928](https://github.com/trymirai/uzu/pull/928), [#1022](https://github.com/trymirai/uzu/pull/1022), [#1042](https://github.com/trymirai/uzu/pull/1042), [#1232](https://github.com/trymirai/uzu/pull/1232), [#1417](https://github.com/trymirai/uzu/pull/1417) |
| unpolar | **brak**: Weaver buduje drzewo draftów dla speculative decoding, a unpolar niczego nie generuje i czyta tylko logity kodów opcji na ostatniej pozycji |

**Problem.** Pule kandydatów DFlash ([T8](#t8-dflash-blokowy-drafter-i-obcięcie-jego-prefillu-oraz-readoutu)) nie zależą od ścieżki: kandydat na głębokości d nie wie, który token wybrano na d − 1. Drzewo złożone z takich pul wydaje budżet na niespójne ścieżki. Weaver to drugi mały transformer, który ocenia kandydatów warunkowo na przodkach węzła.

**Mechanizm.** HEAD: `encodable_block/weaver.rs`, `weaver_layer.rs`, `weaver/weaver_selection.metal`, `attention/ancestor_attention.metal`, `config/weaver.rs`.

1. `WeaverConfig`: `num_layers`, `num_heads`, `max_depth`, `candidate_pool_size`; tylko BF16. Prefiks to stan ukryty korzenia (po final norm modelu docelowego) i wiersze ukryte draftu DFlash; po `hidden_state_projection` i warstwach Weavera zostaje z nich tylko K/V (`WeaverPrefixKvCache`).
2. Krok węzła (batch węzłów frontu): embedding tokenu węzła tablicą modelu docelowego i `embedding_projection`; warstwy z `AncestorAttention`, która widzi KV prefiksu i KV tylko przodków tego węzła (`WeaverNodeKvCache`, RoPE po głębokości w kernelu od [#685](https://github.com/trymirai/uzu/pull/685)); `query_projection`; sparse readout: iloczyny tylko z wierszami embeddingu kandydatów (GatherGemv z [#619](https://github.com/trymirai/uzu/pull/619)), nie z całym słownikiem.
3. Wynik to `residual_logits`, dodawane do logitów puli DFlash dla tej głębokości razem z szumem Gumbela ([T51](#t51-drafting-sprzężony-z-samplingiem-przez-wspólny-szum-gumbela)); `WeaverSelect` bierze top `expand_width` dzieci.
4. Pętla: przez `rounds` rund wybór best-first bierze `expand_per_round` wpisów frontu o najwyższym kluczu wyniku ścieżki i je rozwija. Front i drzewo żyją na GPU ([T10](#t10-budowa-drzewa-draftów-na-gpu-bez-przerwy-na-cpu-między-drafterem-a-weryfikatorem)).
5. Confidence head ([#1042](https://github.com/trymirai/uzu/pull/1042), opcjonalny): z ukrytego stanu draftu, cech puli (`ConfidenceHeadPools`) i `token_features` liczonych przy ładowaniu ocenia nowe krawędzie w każdej rundzie (`encode_round`), a po ostatniej przycina drzewo do budżetu (`encode_prune`, opcjonalnie z tree attention). Działa tylko przy samplingu stochastycznym i zastępuje przycinanie `prune_sigma` (domyślnie 1,5).
6. Kształty ([#763](https://github.com/trymirai/uzu/pull/763)): `shapes.json` mapuje `device.name()` na `DFlashTfmTreeShape`; bez dopasowania i bez klucza „default” spekulacja jest wyłączona. Domyślnie `tree_budget 16`, `max_tree_depth 16`, `rounds 16`, `expand_per_round 4`, `expand_width 4`.

**Efekt.** Sprzęt podają tylko #927 i #1232:

- PR #637: „Caches store KV only, not QKV. Prefix queries are never attended against. −33% cache memory.”; „~2% faster `build_prefix`”.
- PR #658: „skip last round of expansion/topk and frontier scatter. 10% faster”.
- PR #927 (M5 Max): „~8us reduced per specdec”; PR #928: „saved ~ 0.15 - 0.3 ms per round”; PR #1022: „Reduce 15 dispatches and have ~2% draft speedup”.
- PR #1232: „4.8x on M5 Max, 3.9x on M5” (kernel), „Full draft (Dash) 4.8ms -> 4.37ms”.
- PR #1417, µs: „Pools | 22.1 → 6.4”, „TreeAttention | 49.7 → 33.8”, „Short-K Gemm | 477.6 → 448.7”. PR #1042 pokazuje porównanie tylko na dwóch obrazkach, bez liczb w tekście.

**Koszty i ograniczenia.** Interpretacja: koszt draftu to `rounds` kolejnych małych przebiegów, każdy ograniczony opóźnieniem, dlatego strojenie liczy dispatche. Fused `WeaverSelect` działa tylko przy `expand_per_round <= 4`, bez szumu przycinania i bez confidence head. Każdy model potrzebuje wytrenowanych wag Weavera i głowy, a urządzenie spoza `shapes.json` bez klucza „default” nie dostaje spekulacji.

**Jak przenieść do innych silników.** Re-ranker zależny od ścieżki nad stałą pulą kandydatów: readout tylko po id z puli (k ≤ 512 wierszy zamiast słownika), attention tylko po przodkach, front i wybór na urządzeniu. Kształt drzewa trzymać jako dane per urządzenie, nie w kodzie.

**Przydatność dla unpolar.** Brak. unpolar niczego nie generuje: po prefillu liczy softmax float32 po logitach kodów opcji na ostatniej pozycji, więc nie buduje drzew ani nie wybiera kandydatów. Jedyny wspólny pomysł, readout tylko dla wybranych wierszy, dotyczy unpolar w innej formie: readoutu ograniczonego do kodów odpowiedzi, ocenianego w [T18](#t18-decision-models-klasyfikacja-w-jednym-przebiegu-z-readoutem-tylko-dla-kodów-odpowiedzi).

### T10. Budowa drzewa draftów na GPU bez przerwy na CPU między drafterem a weryfikatorem

![T10: Budowa drzewa draftów na GPU bez przerwy na CPU między drafterem a weryfikatorem](trymirai--uzu/t10.svg)

| | |
| --- | --- |
| Kategoria | `speculative-decoding` |
| Commity | [`a9853515541f`](https://github.com/trymirai/uzu/commit/a9853515541f498142c34ba13521ca1b28870292) wprowadzenie: front Weavera na GPU, wszystkie rundy w jednym command buffer, [`52eed7da2718`](https://github.com/trymirai/uzu/commit/52eed7da27185ac8fe22bce0882cd1c88260e0fb) `LinearizeTree` i `LinearizeChain` na GPU, trie w `BatchTopology`, RoPE na GPU, [`b9a96d091649`](https://github.com/trymirai/uzu/commit/b9a96d091649ea78852bc7667a3faac0c53cd8ca) draft DFlash wysyłany przed kodowaniem rund, [`23ca9e006b38`](https://github.com/trymirai/uzu/commit/23ca9e006b38c7f1eccb512475b3bd16ae0132d0) porządki po #1080: następny przebieg w kolejce przed odczytem tokenów, [`112c12356a82`](https://github.com/trymirai/uzu/commit/112c12356a82cc5ec6c3b5075f87f979ae0f59cd) accept modelu docelowego kodowany za następnym draftem |
| PR | [#628](https://github.com/trymirai/uzu/pull/628), [#1080](https://github.com/trymirai/uzu/pull/1080), [#1229](https://github.com/trymirai/uzu/pull/1229), [#1228](https://github.com/trymirai/uzu/pull/1228), [#1359](https://github.com/trymirai/uzu/pull/1359) |
| unpolar | **brak**: technika usuwa przerwy między drafterem, budową drzewa a weryfikatorem; unpolar nie ma draftera ani weryfikatora, a jedyny odczyt na hosta to logity, których i tak potrzebuje |

**Problem.** W [#625](https://github.com/trymirai/uzu/pull/625) każda runda Weavera ([T9](#t9-weaver-drzewo-draftów-z-uczonym-re-rankingiem-confidence-head-i-kształtami-drzewa-per-urządzenie)) robiła submit, `wait_until_completed` i kopię na hosta, po czym CPU wybierało następne węzły z `BinaryHeap`: jeden obieg CPU–GPU na rundę. Na końcu CPU porządkowało drzewo w DFS i wysyłało tokeny, rodziców i głębokości do weryfikatora. Interpretacja: kernele jednej rundy są małe, więc GPU głównie czekało na hosta.

**Mechanizm.**

1. [#628](https://github.com/trymirai/uzu/pull/628): front (token, rodzic, głębokość, skumulowany logprob, klucz wyniku, flaga aktywności) i spakowane drzewo żyją w buforach GPU. `WeaverFrontierSelect` (jedna threadgroup 256 wątków, redukcje `simd_max`/`simd_min` po najwyżej 2048 slotach) wybiera zwycięzców, scatter (później `insert_children`) zapisuje dzieci. Wszystkie rundy idą w jednym command buffer z jednym czekaniem na końcu. CPU nadal kopiowało drzewo, układało je w DFS (`finish_tree`) i wysyłało do weryfikatora.
2. [#1080](https://github.com/trymirai/uzu/pull/1080): `linearize_tree.metal` buduje na GPU tablicę `TrieNode` w kolejności DFS (z przedziałami `trie_start`/`trie_end`, [T7](#t7-weryfikacja-drzewa-draftów-w-jednym-przebiegu-modelu-docelowego)), id tokenów i seedy węzłów. `propose_tree` przyjmuje bufory GPU (output norm i token modelu docelowego), a przebieg weryfikatora jest kodowany zaraz za drafterem. Podprojekt #1086 zrównoleglił `LinearizeTree`; w HEAD kernel ma 8 simdgroup i wybiera zwycięzcę redukcjami `simd_max` i `simd_min`. CPU czyta tokeny wyjściowe i węzły dopiero po weryfikacji, do akceptacji i gramatyki.
3. [#1229](https://github.com/trymirai/uzu/pull/1229): `encode_draft` (DFlash) jest wysyłany jako pierwszy, więc GPU liczy draft, gdy CPU koduje rundy Weavera.
4. [#1228](https://github.com/trymirai/uzu/pull/1228) i [#1359](https://github.com/trymirai/uzu/pull/1359): następny przebieg stoi w kolejce za akceptacją („NOTE: not a CPU bubble. The next pass has already been queued behind the accept.”), a „The draft does not read the target state, so the target's accept of the previous step is encoded after the draft instead of before it.”
5. Zostaje jedna przerwa: gdy poprzedni krok nie zaakceptował całego drzewa, następny draft musi znać zaakceptowany wiersz („TODO(perf): CPU-bubble: for `accepted_indices`, to find where the root of the speculator should be”, `stream.rs` w HEAD). Przy pełnej akceptacji draft czyta bufory GPU wprost.

**Efekt.**

- PR #628 (sprzęt nie podany): „Speedup weaver 50%/DFlash + weaver pass ~20%”.
- #1086, drzewo / front / budżet, sprzęt nie podany: „61 / 244 / 16 | 1,617 µs | 94 µs | **17×**”, „61 / 976 / 32 | 7,894 µs | 66 µs | **119×**”, „61 / 1,952 / 32 | 15,123 µs | 74 µs | **203×**”. Interpretacja: „Original” to pierwsza, szeregowa wersja kernela GPU z tego samego PR, nie dawny kod CPU.
- PR #1359 (ms na krok, sprzęt nie podany): „Accept reorder | Accept off critical path | −0.21 | 1.5 %” przy całej serii „14.04 ms” → „13.23 ms”.
- PR #1229 i #1228: bez liczb.

**Koszty i ograniczenia.** Bufory mają stałą pojemność (`FRONTIER_MAX_SLOTS` 2048, `FRONTIER_MAX_WIDTH` 32), a puste miejsca wypełniają węzły `TrieNode{0xffffffff, 0, 0, -1}`. Kształt drzewa zależy od danych w buforach GPU, więc host nie widzi go bez readbacku. Akceptacja i gramatyka zostają na CPU, a częściowa akceptacja nadal zatrzymuje następny draft.

**Jak przenieść do innych silników.** Kodować drafter, budowę drzewa i weryfikator jako kolejne przebiegi GPU, bez decyzji hosta pomiędzy; pierwszy etap wysłać wcześnie, by kodowanie na CPU nakładało się na pracę GPU; pracę, która nie czyta wyniku poprzedniego kroku, kodować przed pracą, która go czyta.

**Przydatność dla unpolar.** Brak. unpolar nie ma draftera, drzewa ani weryfikatora: liczy prefill elementu, kopię stanu i prefill pytania, a potem czyta logity kodów opcji na ostatniej pozycji. Ten odczyt jest wynikiem, nie przerwą między etapami GPU, a na iOS GPU w ogóle nie jest używane.

### T11. Decode łańcuchowany na GPU: kilka przebiegów w locie i token z samplingu podawany bez CPU

![T11: Decode łańcuchowany na GPU: kilka przebiegów w locie i token z samplingu podawany bez CPU](trymirai--uzu/t11.svg)

| | |
| --- | --- |
| Kategoria | `cpu-overhead` |
| Commity | [`0930977fdbd5`](https://github.com/trymirai/uzu/commit/0930977fdbd58cadef10e79253d7212212172c3b) wprowadzenie: paczka przebiegów decode bez odczytu na CPU, [`9f1f07ea186b`](https://github.com/trymirai/uzu/commit/9f1f07ea186b46b6dff83b674228490691a2d5bf) rozszerzenie na modele z attention: maska aktualizowana na GPU, [`2991720d2258`](https://github.com/trymirai/uzu/commit/2991720d2258c9b3317d0482a1c988d531b881af) poprawka dla krótkich promptów, [`4a386eba7cf8`](https://github.com/trymirai/uzu/commit/4a386eba7cf8290f17fca80bab3618f07548c937) nowy silnik: następny przebieg kolejkowany przed odczytem poprzedniego |
| PR | [#52](https://github.com/trymirai/uzu/pull/52), [#59](https://github.com/trymirai/uzu/pull/59), brak numeru PR, [#1078](https://github.com/trymirai/uzu/pull/1078) |
| unpolar | **brak**: technika dotyczy tylko pętli decode, a unpolar niczego nie generuje; na element robi dwa prefille i czyta logity raz |

**Problem.** W decode token z przebiegu N jest wejściem przebiegu N+1. W prostej pętli CPU czeka na koniec przebiegu, czyta token, sprawdza EOS, zapisuje wejście, aktualizuje maskę attention i dopiero wtedy koduje i wysyła następny command buffer. GPU w tym czasie stoi, a przy małym modelu przebieg trwa kilka milisekund, więc ta przerwa jest dużą częścią kroku.

**Mechanizm.**

1. #52 (`generator/generator.rs::async_generate`): po prefillu pozycje i ziarna RNG dla wszystkich przyszłych tokenów trafiają raz do buforów GPU, a każdy przebieg bierze swoje po indeksie. Przebieg czeka na wartość N `MTLEvent` i sygnalizuje N+1; na końcu `copy_sampled_token` kopiuje token (u32) do wejścia `token_ids` następnego przebiegu (u64), a `copy_token_to_results` do `results[slot]`. CPU wysyła do `batch_size` przebiegów bez odczytu, a tokeny zbiera z callbacków zakończenia przez kanał mpsc i dopiero tam sprawdza EOS i limity. Domyślny rozmiar paczki (`AsyncBatchSize::resolve`, klasa urządzenia z nazwy GPU, model duży przy `model.safetensors` > 4 GiB): duży model 32 (Ultra i Max), 4 (iPhone), 8 (inne); mały model 256, 8 i 64. Tylko bez speculatora i, w tym commicie, bez warstw attention. Ten sam commit dodał `EncoderResolver`, który koduje kolejne kernele w jednym compute encoderze.
2. #59: modele z attention. CPU nie buduje już maski przy każdym przebiegu; jednowątkowy kernel `update_attention_mask` odsłania najnowszy slot pierścienia i maskuje usunięty dla warstw sliding window. `2991720d2258` poprawia wzór najnowszego slotu, gdy pierścień jest krótszy od okna (krótkie prompty).
3. #1078 (nowy silnik, `engine/language_model/stream/stream.rs`): automat stanów zastępuje jedna funkcja async `get_and_queue_pass`, która kolejkuje przebieg N+1 przed rozwiązaniem przebiegu N. Gdy poprzedni batch jest płaski i przyjęty w całości, następny przebieg bierze token z `output_tokens_buffer()` poprzedniego zadania kopią na GPU (`encode_copy`); w kodzie: „NOTE: not a CPU bubble. The next job has already been scheduled.” Batche spekulacyjne nadal są rozwiązywane na CPU („TODO(perf): CPU-bubble”). W HEAD nie ma już `AsyncBatchSize`, `token_copy` ani `mask_update`: w locie jest jeden przebieg naprzód, a nie paczka.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** W wersji z #52 do `batch_size - 1` przebiegów liczy się po EOS albo po warunku stopu i jest wyrzucanych. Interpretacja (z notatek): CPU czekał na całą wysłaną paczkę przed wysłaniem następnej, więc GPU opróżniał kolejkę na granicy paczek. Pozycje i ziarna muszą być znane z góry, co wyklucza spekulację; stan maski i pierścienia musi być przesuwany na GPU. Gramatyka potrzebuje poprzedniego tokenu na CPU; HEAD rozwiązuje wtedy poprzednie zadanie przed zbudowaniem bitmaski, równolegle z zakolejkowanym przebiegiem.

**Jak przenieść do innych silników.** Token z samplingu zostaje na GPU i trafia do wejścia następnego przebiegu kopią na GPU; pozycje i ziarna liczy się z góry; co najmniej jeden przebieg czeka w kolejce, zanim CPU odczyta poprzedni; drobne aktualizacje stanu (maska, indeks pierścienia) idą do małych kerneli. Sampling na GPU ([T53](#t53-jeden-fused-kernel-samplingu-bitmask-temperatura-top-k-top-p-min-p-i-gumbel-max)) jest warunkiem, bo inaczej token i tak musi wrócić na CPU.

**Przydatność dla unpolar.** Brak. To optymalizacja pętli decode, a unpolar niczego nie generuje: na element liczy prefill stanu, kopię stanu (`llama_memory_seq_cp`) i prefill pytania, po czym raz czyta logity ostatniej pozycji. Między dwoma prefillami jest zależność od CPU (kopia stanu i zbudowanie batcha pytania), a nie powtarzalny krok, który można zakolejkować z wyprzedzeniem.

### T12. Randomized Hadamard Transform: incoherence processing z fuzją w normie, embeddingu i epilogu GEMM

![T12: Randomized Hadamard Transform: incoherence processing z fuzją w normie, embeddingu i epilogu GEMM](trymirai--uzu/t12.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`32655c2db262`](https://github.com/trymirai/uzu/commit/32655c2db26275ca53337b1fbd2285e524299ad3) wprowadzenie z fuzją w normie, GEMV i GEMM, [`aae4e743ebf8`](https://github.com/trymirai/uzu/commit/aae4e743ebf839211d3c8f0a3246dcd1f834702a) rozszerzenie na `GatedActMul`, [`72c48b316709`](https://github.com/trymirai/uzu/commit/72c48b316709c0c49a3bb1eee774ff8f00dd26b4) poprawka: odroczony RHT i bias po RHT, [`c92723bdc04e`](https://github.com/trymirai/uzu/commit/c92723bdc04e40f55286de458a457172ce62c5b6) strojenie: 4 wartości na wątek, [`fba284dc4cc1`](https://github.com/trymirai/uzu/commit/fba284dc4cc1cc0fc0a4aecda394c7bd951c8642) strojenie: motylek przez `fma`, [`63d712777b3a`](https://github.com/trymirai/uzu/commit/63d712777b3ac340dd71bba206bbc5db22159532) rozszerzenie: blok 128, [`8b666cc056e2`](https://github.com/trymirai/uzu/commit/8b666cc056e2bf8dfe03afb0888e0707eae9b584) strojenie: wektorowy RHT wyjścia, [`a44485768afd`](https://github.com/trymirai/uzu/commit/a44485768afd8efa5540a016f52903aa84bd3612) rozszerzenie na gated residual, [`f12a03d142c0`](https://github.com/trymirai/uzu/commit/f12a03d142c072707bad4751f16548a75bcb577b) epilogi w FP32 |
| PR | [#277](https://github.com/trymirai/uzu/pull/277), [#704](https://github.com/trymirai/uzu/pull/704), [#874](https://github.com/trymirai/uzu/pull/874), [#910](https://github.com/trymirai/uzu/pull/910), [#1165](https://github.com/trymirai/uzu/pull/1165), [#1171](https://github.com/trymirai/uzu/pull/1171), [#1183](https://github.com/trymirai/uzu/pull/1183), [#1315](https://github.com/trymirai/uzu/pull/1315), [#1425](https://github.com/trymirai/uzu/pull/1425) |
| unpolar | **brak**: RHT niczego nie przyspiesza, tylko poprawia dokładność kwantyzacji wag i aktywacji int8, czego żaden commit nie mierzy; unpolar ma Q8_0 i aktywacje F32 w BLAS-ie, a obrócone wagi to pochodna modelu spoza listy MODEL-04 |

**Problem.** Kwantyzacja symetryczna ma jedną skalę na grupę wag (w A8W8 także na 128 aktywacji). Jedna duża wartość wyznacza skalę i reszta grupy dostaje mało poziomów. Rotacja ortogonalna R rozkłada ją na cały blok, a iloczyn się nie zmienia: (W·Rᵀ)·(R·x) = W·x. Interpretacja: commity nie opisują tej motywacji; „incoherence processing” to termin z QuIP i QuaRot.

**Mechanizm.**

1. `HybridSpec { quantization_spec, incoherence_spec }` z `HadamardSpec { block_size, processing_mode: Input | Output | InputOutput }` (`config/weight_matrix/hybrid_spec.rs`). Interpretacja z kodu runtime: konwerter zapisuje wagi już obrócone, a silnik obraca tylko aktywacje.
2. Wejście: znaki ±1 (`input_factors`, int32), potem znormalizowana transformata Walsha-Hadamarda w blokach 32, od [#1171](https://github.com/trymirai/uzu/pull/1171) też 128. Wyjście: transformata w blokach 32 i `output_factors`.
3. Rotację liczy kernel, który i tak pisze aktywację: norma ([T40](#t40-fuzja-w-rmsnorm-dodanie-residuala-kopia-shortcut-i-rotacja-hadamarda)), `GatedActMul` razem z kwantyzacją int8 wejścia down projection ([#704](https://github.com/trymirai/uzu/pull/704)), epilog GEMV i GEMM (`gemm_rht.h`), lookup embeddingu i gated residual ([#1315](https://github.com/trymirai/uzu/pull/1315)). Gdy wybrany kafelek jest mniejszy niż blok 32 („tile(<32)”), RHT robi osobny dispatch `ActivationTransform` ([#874](https://github.com/trymirai/uzu/pull/874)).
4. Arytmetyka: [#277](https://github.com/trymirai/uzu/pull/277) miał 5 kroków `simd_shuffle_xor` po jednej wartości na lane; [#910](https://github.com/trymirai/uzu/pull/910): „5 simdgroup_shuffle -> 2 thread shuffle + 3 simdgroup_shuffle”; [#1165](https://github.com/trymirai/uzu/pull/1165): krok motylka jako `fma(chunk, ±1, partner)`. W HEAD `hadamard::simdgroup_transform` liczy blok 32 na 8 lane'ach po 4 wartości.
5. [#1425](https://github.com/trymirai/uzu/pull/1425): „Run Metal Hadamard and bias in FP32. Round once.” i „Drop the extra pass and simplify routing.”

**Efekt.** Model nie jest podany w żadnym PR, a pomiaru dokładności nie ma.

- PR #910: „20~30% faster kernel-wise”; PR #1165: „m5 flat, 3% faster m4, 10% faster m2”.
- PR #1183: „GEMM 1–10% faster, embedding up to 1.8× faster”; PR #1315: „Verify −4–5 % (−0.3–0.5 ms), prefill 1k −13 %”.
- PR #1425, czas GPU: „W8 prefill, M5 / Pro / Max | −8.2% / −7.1% / −7.8%”, ale „Large W4 ScaleBias, M5 Max | +5.2–5.6%”.

**Koszty i ograniczenia.** log2(blok) etapów dodawań na wartość i wektor znaków int32 na wejście i wyjście. Stan ukryty zostaje nieobrócony, więc każda warstwa liniowa obraca swoje wejście. Do #874 rotacja wyjścia odbierała małym batchom ich kafelek GEMV i bias szedł przed RHT; #913, #1421 i #1425 poprawiały zaokrąglenia. Model trzeba przekonwertować.

**Jak przenieść do innych silników.** Offline pomnożyć wagi przez D·H, potem kwantyzować; online obrócić wejście w kernelu, który je produkuje. llama.cpp ma FWHT na CPU (`ggml_compute_forward_fwht`) dla rotacji KV ([raport llama.cpp, T40](ggml-org--llama.cpp.md#t40-rotacja-hadamarda-przed-kwantyzacją-kv-cache)); ExLlamaV3 obraca wagi Hadamardem 128 ([raport ExLlamaV3, T1](turboderp-org--exllamav3.md#t1-format-exl3-trellis-na-kafelkach-1616-z-proceduralnym-codebookiem-i-rotacjami-hadamarda)).

**Przydatność dla unpolar.** Brak. RHT dokłada pracę w każdej warstwie liniowej i nie oszczędza pamięci; zyskiem jest dokładność kwantyzacji (uzu używa go przy wagach 2, 4 i 8 bitów i przy aktywacjach int8 ze skalą na 128 wartości), a tej żaden commit nie mierzy. unpolar ma Q8_0 (skala na 32 wagi), a na iOS BLAS mnoży aktywacje F32. Obrócone wagi to nowy plik modelu spoza MODEL-04 (brak zmian, przycięcie słownika, destylowany uczeń), a obracanie przy ładowaniu byłoby repackingiem. Interpretacja: technika miałaby sens tylko, gdyby karta O07 (aktywacje w Q8_0) przesunęła odczyty o więcej niż 0,01; wymagałaby wtedy zmiany reguły.

### T13. KV cache w INT8: wiersze obrócone Hadamardem, skale bf16 na wiersz i kafelki pod MMA

![T13: KV cache w INT8: wiersze obrócone Hadamardem, skale bf16 na wiersz i kafelki pod MMA](trymirai--uzu/t13.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`09ef61fd8505`](https://github.com/trymirai/uzu/commit/09ef61fd8505723817095a844ec02a40043e28e2) wprowadzenie: układ, kernel prepare z rotacją i kwantyzacją, kernel update, [`72286062d735`](https://github.com/trymirai/uzu/commit/72286062d7356a69e14d9513f44d38c38bb160f6) wpięcie do attention: `KVStorage::Int8` i grouped kernel INT8 tylko na MXU, [`597e5e5013cb`](https://github.com/trymirai/uzu/commit/597e5e5013cbd05cd4a676e6533587ced96e3901) rozszerzenie na head_dim 128, [`0b2a36633670`](https://github.com/trymirai/uzu/commit/0b2a3663367002625a488c0f7dba3529d51c18ee) strojenie ścieżki pre-M5: kody i skale w half w threadgroup memory, [`6c3e3176ca13`](https://github.com/trymirai/uzu/commit/6c3e3176ca133719ece1b88e0b04035706aefa06) zmiana: skale K i V poza stagingiem w ścieżce simdgroup |
| PR | [#933](https://github.com/trymirai/uzu/pull/933), [#943](https://github.com/trymirai/uzu/pull/943), [#971](https://github.com/trymirai/uzu/pull/971), [#1059](https://github.com/trymirai/uzu/pull/1059), [#1203](https://github.com/trymirai/uzu/pull/1203) |
| unpolar | **częściowa**: KV trzyma tylko 6 warstw attention (12,6 MB w F16); format uzu dałby ok. 6,3 MB, czyli tylko ok. 0,34 MB mniej niż Q8_0 z b12110, a kwantyzowany KV na CPU traci kafelkowy kernel FA (karta O11) |

**Problem.** KV cache w bf16 zajmuje 4 × D bajtów na token i głowę KV (K i V po D kanałów), a attention czyta go w każdym kroku decode i w każdym chunku prefillu. Kwantyzacja do int8 z jedną skalą na wiersz traci precyzję, gdy kilka kanałów ma duże wartości (outliery): skala dopasowuje się do największej wartości i reszta wiersza dostaje mało poziomów.

**Mechanizm.**

1. [#933](https://github.com/trymirai/uzu/pull/933): kernel `AttentionPrepareInt8` (`prepare_int8.metal`) po RoPE mnoży każdy kanał przez stały wzór znaków ±1 (`ROTATION_SIGN_BITS`) i liczy transformatę Hadamarda po całej głowie w obrębie simdgroup (`simdgroup_hadamard_transform`). Potem kwantyzuje symetrycznie każdy wiersz (token, głowa KV): `scale = absmax / 127`, kod `rint(x / scale)` obcięty do ±127. Kody K to `int8`, kody V to `uchar` z przesunięciem `V_CODE_BIAS = 128`.
2. Układ: bloki `TILE_KEYS = 32` kluczy × `TILE_DIMS = 16` kanałów (`FRAGMENT_BYTES = 512`), linie permutowane przez `mma_lane`, więc simdgroup ładuje fragment MMA (operand mnożenia macierzy na rejestrach) wprost z pamięci; V jest dodatkowo dzielone na plastry `SLICE_DIMS = 64`. Skale leżą w kolejności kafelków kluczy (`scale_index`), żeby dało się je mapować stronami razem z kodami ([T17](#t17-rzadkie-bufory-kv-cache-rezerwacja-całego-kontekstu-i-mapowanie-stron-256-kib-na-żądanie)).
3. [#943](https://github.com/trymirai/uzu/pull/943): `KVStorage::{BF16, Int8}`, INT8 tylko gdy `supports_int8()`: MXU (jednostki macierzowe GPU w M5 i A19), head_dim 256, causal, bez sinks i sliding window. Ten sam PR dodał wariant INT8 grouped kernela attention ([T6](#t6-grupowany-kernel-attention-z-fuzją-gqa-dla-krótkich-sufiksów)). [#971](https://github.com/trymirai/uzu/pull/971) dodał head_dim 128.
4. GPU przed M5: [#1059](https://github.com/trymirai/uzu/pull/1059) ładuje kafelki int8 do threadgroup memory jako half z nałożoną skalą („K/V/Q are staged as half after scaling (values stay far below 65504)”), więc simdgroup MMA liczy w half. [#1203](https://github.com/trymirai/uzu/pull/1203) przeniósł skale K i V na wyniki i prawdopodobieństwa (tabela 128 kluczy w threadgroup memory).

W HEAD `KVCache` (`encodable_block/mixer/attention/state.rs`) ma tylko `k_codes`, `v_codes`, `k_scales`, `v_scales` i `layout`. Wariantu BF16 nie ma, a pliku `kv_storage.rs` z #943 już nie ma. `kv_layout()` wybiera `MxuTiled` na M5 i `RowMajor` na starszych GPU. `AttentionPrepare` (`prepare.metal`, `HEAD_DIM` 64, 128, 256 i 512) obraca i kwantyzuje Q, K i V (`kv_quantize_row` w `int8_quantization.h`), a epilog attention (`rotated_output.h`) odwraca rotację wyniku („inverse Hadamard + sign”).

**Efekt.** Commity i PR nie podają pomiarów samego INT8 KV wobec bf16 (pamięci, czasu ani jakości). Jedyna liczba dotyczy strojenia ścieżki pre-M5:

- PR #1069 (w #1059): „Attention -15 to -17 % on M1/M2, -8 to -12 % on M3/M4; 64k prefill -4.9 % on M2 Pro.”

Interpretacja: na token i głowę KV cache trzyma 2 × (D + 2) bajtów (kody K i V plus dwie skale bf16) zamiast 4 × D, czyli dla D = 256 516 B zamiast 1 024 B.

**Koszty i ograniczenia.** Kernel prepare liczy rotację i redukcję absmax, zapytania trzeba obrócić tak samo, a wynik attention obrócić z powrotem. Układ jest nieprzezroczysty dla reszty silnika (`backend_opaque_layout`) i związany z kształtem fragmentów MMA, więc każda kopia wierszy idzie przez kernel znający układ ([T25](#t25-kernel-kopiowania-zaakceptowanych-wierszy-kv-wariant-tylko-dla-kluczy-i-odczyty-przed-zapisami)). Jedna skala na 256 wartości i brak obsługi outlierów poza rotacją. Początkowo tylko M5 i head_dim 256.

**Jak przenieść do innych silników.** Przed kwantyzacją K i V pomnożyć wiersz przez stały wektor znaków ±1 i macierz Hadamarda, Q obrócić tą samą macierzą, a wynik attention obrócić z powrotem; iloczyny skalarne się nie zmieniają, bo rotacja jest ortonormalna. Skale trzymać osobno w kolejności kafelków, żeby stronicować je razem z kodami, a kafelki układać pod fragment jednostki macierzowej.

**Przydatność dla unpolar.** Częściowa. W `qwen35` KV cache ma tylko 6 z 24 warstw (attention): 12,6 MB w F16 przy `n_ctx` 1 024 (2 głowy KV × 256 kanałów). Interpretacja: format uzu to 6 × 2 × 2 × (256 + 2) B × 1 024 = 6 340 608 B, ok. 6,3 MB, a Q8_0 z b12110 ok. 6,7 MB ([raport llama.cpp, T35](ggml-org--llama.cpp.md#t35-typy-i-układ-kv-cache-f16-kwantyzowane-k-i-v-oraz-fp8)). Nowy typ ggml ze skalą na 256 wartości oszczędziłby więc tylko ok. 0,34 MB więcej, a skala na 256 wartości jest grubsza niż skala Q8_0 na 32. Do przeniesienia zostaje rotacja. b12110 już obraca K (`n_rot_k = 256`) i V (64) przy kwantyzowanym KV ([raport llama.cpp, T40](ggml-org--llama.cpp.md#t40-rotacja-hadamarda-przed-kwantyzacją-kv-cache)), ale czystą macierzą Walsha-Hadamarda (`ggml_gen_hadamard`), bez znaków ±1. Na CPU kwantyzowany KV traci kafelkowy kernel FA w prefillu (T35). Kroki:

1. Karta O11: w `BasalRuntime` ustawić `type_k = type_v = GGML_TYPE_Q8_0`, w logu potwierdzić `n_rot_k = 256` i `n_rot_v = 64`. Na iPhone Air zmierzyć trzy świeże procesy przy `n_ubatch` 64 i 128: pik `phys_footprint`, ms na element, odczyty w granicy 0,01 od stockowego b12110.
2. Tylko jeśli odczyty wyjdą poza 0,01: patch w kopii b12110 (karta O12) dodający znaki z uzu. Q i K mnożyć przez jeden wektor ±1, a V przez drugi (`ggml_mul`) przed istniejącą rotacją; wynik attention po rotacji powrotnej pomnożyć jeszcze raz przez wektor V. Znaki jako osobny op zostawiają ważną podpowiedź `GGML_HINT_SRC0_IS_HADAMARD`, więc CPU dalej liczy FWHT. Powtórzyć pomiar z kroku 1.

### T14. Kwantyzacja aktywacji do int8 (A8W8, A8W4) i iloczyny int8 na MXU

![T14: Kwantyzacja aktywacji do int8 (A8W8, A8W4) i iloczyny int8 na MXU](trymirai--uzu/t14.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`be76599ed8c2`](https://github.com/trymirai/uzu/commit/be76599ed8c21b05046ae2083bad74b67a7d8f88) wprowadzenie: aktywacje int8 po RHT, GEMM int8 na MXU, [`6ad005d6c868`](https://github.com/trymirai/uzu/commit/6ad005d6c8683346a195899b4b7ee2cff7d91143) strojenie: sumy grup z kwantyzacji zamiast drugiego MMA, [`4978ea27a1f0`](https://github.com/trymirai/uzu/commit/4978ea27a1f0f366043ba6dcd07eb6c349d97632) rozszerzenie: kody wag ze znakiem, int4 na MXU, [`1d426509dcfc`](https://github.com/trymirai/uzu/commit/1d426509dcfcaf2b611a19af723932ce8629f850) strojenie: grupa aktywacji 128, skale raz na grupę, [`aae4e743ebf8`](https://github.com/trymirai/uzu/commit/aae4e743ebf839211d3c8f0a3246dcd1f834702a) fuzja kwantyzacji z `GatedActMul`, [`040adf2fa9ed`](https://github.com/trymirai/uzu/commit/040adf2fa9eda4194e5ed0a0cb591b58479b8c23) strojenie małego M, [`40cc9df7c91a`](https://github.com/trymirai/uzu/commit/40cc9df7c91a2f94aa6be97b4778dec69e2d2d33) rozszerzenie na untied readout, [`6c4fa4f04e83`](https://github.com/trymirai/uzu/commit/6c4fa4f04e8361a0ec0bf0414ea68b552f9c57f1) usunięcie grup aktywacji 32 i 64, [`3c06bed9651b`](https://github.com/trymirai/uzu/commit/3c06bed9651b63d82bdbea09554ec9757f0120e5) strojenie A8W4 dla 16 wierszy, [`86334b4c0558`](https://github.com/trymirai/uzu/commit/86334b4c055880fa3447c72e0cbfbb56deafebc8) rozszerzenie: decode GEMM int8 na wagach MXU-tiled, [`41d61a091af1`](https://github.com/trymirai/uzu/commit/41d61a091af1180c5a282cd95008814929044b39) routing M = 2–4 do GEMM int8, [`730cb0f2e677`](https://github.com/trymirai/uzu/commit/730cb0f2e677d6c7941d5a9a79067a2c7eead59c) poprawka: korekta W8 w FP32 |
| PR | [#614](https://github.com/trymirai/uzu/pull/614), [#647](https://github.com/trymirai/uzu/pull/647), [#649](https://github.com/trymirai/uzu/pull/649), [#687](https://github.com/trymirai/uzu/pull/687), [#704](https://github.com/trymirai/uzu/pull/704), [#764](https://github.com/trymirai/uzu/pull/764), [#862](https://github.com/trymirai/uzu/pull/862), [#905](https://github.com/trymirai/uzu/pull/905), [#911](https://github.com/trymirai/uzu/pull/911), [#951](https://github.com/trymirai/uzu/pull/951), [#1312](https://github.com/trymirai/uzu/pull/1312), [#1418](https://github.com/trymirai/uzu/pull/1418) |
| unpolar | **częściowa**: kernele i pomiary (PR #614: od 1.40× do 2.11× na A19) dotyczą tylko MXU GPU M5/A19, których nie używa ani iPhone bez Metalu, ani Mac M4; przenosi się algorytm karty O07, który ggml-cpu ma już dla Q8_0 × Q8_0, ale na iOS przejmuje te mnożenia BLAS |

**Problem.** W ścieżce bf16 × W8 kafel wag trzeba zdekwantyzować do bf16 w pamięci threadgroup przed każdym MMA. MXU (jednostki macierzowe GPU w M5 i A19, dostępne przez Metal 4 i Metal Performance Primitives) mnożą też int8 × int8 z akumulacją int32, więc przy aktywacjach int8 krok dekwantyzacji wag znika.

**Mechanizm.**

1. Kwantyzacja aktywacji: obrót RHT ([T12](#t12-randomized-hadamard-transform-incoherence-processing-z-fuzją-w-normie-embeddingu-i-epilogu-gemm)), potem symetryczny int8 na grupę: `scale = max|x| / 127`, `q = clamp(round(x/scale), -127, 127)`, skala f32. Grupa 32 w [#614](https://github.com/trymirai/uzu/pull/614), od [#687](https://github.com/trymirai/uzu/pull/687) 128, po [#905](https://github.com/trymirai/uzu/pull/905) tylko 128. Kod w HEAD: `common/activation_quantization.h`, wołany przez `ActivationTransform` ([#649](https://github.com/trymirai/uzu/pull/649)) i `GatedActMul`, który od [#704](https://github.com/trymirai/uzu/pull/704) kwantyzuje wejście projekcji down w tym samym kernelu.
2. GEMM (`gemm/common/mxu_mma_core.h`, `schedules/integer.h`): kafel aktywacji int8 × kafel wag int8 (albo int4) na MXU, akumulator `Fragment<int, ...>`. Suma int32 pary (grupa aktywacji, grupa wag) jest mnożona przez `a_scale · w_scale`; od #687 „Grouped drain: accumulate int32 products across a scale group and apply scales once per group instead of per chunk”.
3. Wagi z biasem albo zero-pointem potrzebują korekty Σ_k A_q[row,k]·(scale·midpoint + bias). #614 liczył tę sumę drugim MMA z kaflem jedynek; [#647](https://github.com/trymirai/uzu/pull/647): „the quantize kernel emits it with one simd_sum over codes already in registers”, a GEMM dodaje ją „as the rank-1 update it always was — once per weight group instead of once per activation chunk”.
4. #649 przy ładowaniu zamienia kody bez znaku na kody ze znakiem (XOR `0x88` dla U4, `0x80` dla U8), więc wagi symetryczne idą do MXU jako `int4b` albo int8 bez korekty punktu środkowego ([T34](#t34-przepakowanie-układu-wag-przy-ładowaniu-kafelki-mxu-i-przeplecione-wiersze)).
5. Wybór w HEAD (`matmul_metal_kernel.rs`): `select_activation_quantization` wymaga m.in. `supports_mxu`, bf16 na wejściu i wyjściu, K podzielnego przez 128 i układu MXU-tiled; dla M = 2–4 `select_activation_format` waży GEMV i GEMM int8 ([#1312](https://github.com/trymirai/uzu/pull/1312)), a M = 1 zostaje na GEMV bf16 ([T4](#t4-zunifikowany-gemv-dla-decode-jedno-źródło-dla-wag-pełnej-precyzji-i-kwantyzowanych-oraz-tablice-strojenia)). [#862](https://github.com/trymirai/uzu/pull/862) przepuszcza tą drogą też untied readout (LM head).

Vulkan ma ścieżkę int8 przez `CoopMat<int8_t>` ([T58](#t58-backend-vulkan-kernele-slang-planner-matmul-i-cooperative-matrix-int8-oraz-fp16)); referencyjny backend CPU zamienia int8 na f32 i mnoży w f32.

**Efekt.**

- PR #614, A19, „RHT `linear_a8w8` vs RHT `linear_abf16w8`”: „8×2048×2048 | 42.720 µs | 90.254 µs | 2.11×”, „128×2048×2048 | 167.11 µs | 252.57 µs | 1.51×”, „256×4096×2048 | 726.78 µs | 1.0152 ms | 1.40×”.
- PR #647: przed poprawką wariant z biasem kosztował dwa razy tyle co symetryczny: „bias/sym measured exactly 2.00”.
- PR #649: „the local iPhone benches show up to 15 % perf improvement on the a8w4 benches over the previous iter”.
- PR #764: „5% faster kernel wised, 2.5% e2e”; PR #911 (weryfikacja 16 tokenów w speculative decoding): „15% faster kernel-wise, save 3ms per verify, 6.8% more decode TPS”. Sprzęt i model niepodane.

**Koszty i ograniczenia.** Dodatkowe przejście kwantyzacji, gdy nie da się go wcielić w kernel produkujący aktywację. Pomiary #614 dotyczą warstw z RHT, czyli wag zapisanych po obrocie. Interpretacja: bez obrotu jeden duży kanał ustala skalę całej grupy 128. Zysk maleje z M (2.11× przy 8 wierszach, 1.40× przy 256). Tylko MXU; M = 1 i GPU przed M5 zostają przy bf16.

**Jak przenieść do innych silników.** Algorytm nie zależy od Metalu: symetryczny int8 na grupę aktywacji (skala amax/127), iloczyny int8 → int32 w obrębie grupy wag, skale mnożone raz na grupę, a dla wag z biasem suma kodów grupy aktywacji liczona przy kwantyzacji. Kwantyzację warto wcielić w kernel, który aktywację produkuje. Potrzebny jest sprzętowy iloczyn int8: SDOT albo SMMLA na ARM, cooperative matrix int8 na Vulkanie, MXU na M5.

**Przydatność dla unpolar.** Częściowa. Kernele i pomiary dotyczą MXU: iOS liczy bez Metalu, a floor Mac M4 nie ma MXU, więc kod się nie przenosi; Mac z M5 to opcja na przyszłość, przez Metal 4 tensor API w llama.cpp ([raport llama.cpp, T57](ggml-org--llama.cpp.md#t57-metal-4-tensor-api-na-m5-i-a19)). Przenosi się algorytm, czyli karta O07, a ggml-cpu go już ma: `quantize_row_q8_0` kwantyzuje aktywacje do bloków 32 ze skalą amax/127 w f16, a `ggml_vec_dot_q8_0_q8_0` mnoży int8 × int8 → int32 przez d_x·d_w ([raport llama.cpp, T1](ggml-org--llama.cpp.md#t1-blokowe-formaty-q4_0q8_0-i-kwantyzacja-aktywacji-do-q8_0-w-iloczynach-skalarnych)). Q8_0 jest symetryczne, więc korekta z sumami grup jest zbędna. Obrót RHT wymaga obróconych wag, czyli pochodnego modelu, czego MODEL-04 nie dopuszcza. Interpretacja: blok 32 Q8_0 jest drobniejszy niż grupa 128 uzu, ale dryf odczytów trzeba zmierzyć. Na iOS b12110 mnożenia od 32 wierszy przejmuje backend BLAS: dekwantyzuje Q8_0 do F32 przed `cblas_sgemm`, stąd 26,9 MB „Accelerate scratch” ([raport llama.cpp, T16](ggml-org--llama.cpp.md#t16-backend-blas-wagi-dekwantyzowane-do-f32-i-cblas_sgemm-dla-ubatchy-od-32-tokenów)). uzu porównuje int8 z dekwantyzacją na GPU A19; porównania z SGEMM Accelerate na CPU nie mierzy żaden commit. Kroki (karty O06 i O07):

1. Zbudować slice iOS z `GGML_BLAS=OFF` (albo w kopii b12110 podnieść `min_batch` w `ggml-blas.cpp` powyżej `n_ubatch`, karta O12) i z `-DGGML_CPU_ARM_ARCH` zawierającym `dotprod`, żeby `ggml_vec_dot_q8_0_q8_0` i `tinyBLAS_Q0_ARM` używały SDOT ([raport llama.cpp, T13](ggml-org--llama.cpp.md#t13-llamafile-sgemm-tinyblas-gemm-na-rejestrach-cpu-dla-prefillu-bez-zmiany-układu-wag)).
2. Zmierzyć na iPhone Air trzy świeże procesy przy `n_ubatch` 64 i 128: pik `phys_footprint` (pozycja 26,9 MB powinna zniknąć), ms na element i odczyty w granicy 0,01 od stockowego b12110 (aktywacje zaokrąglane do 8 bitów).
3. Jeśli czas na element nie wzrośnie, wolne MB wydać na `n_ubatch` 128 (karta O10).

### T15. Własne bindingi Metal i model poleceń Metal 4: command buffers, argument tables i residency sets

![T15: Własne bindingi Metal i model poleceń Metal 4: command buffers, argument tables i residency sets](trymirai--uzu/t15.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`42a6bf8228dc`](https://github.com/trymirai/uzu/commit/42a6bf8228dcac3a9f860c40ff49d9b3572185b7) wprowadzenie: własne bindingi `mtl-rs` zamiast crate'a `metal` 0.32, [`2f0737834475`](https://github.com/trymirai/uzu/commit/2f07378344758bba7829baa9a8a1ecd544412a0e) wprowadzenie modelu poleceń Metal 4, [`db288a2d631f`](https://github.com/trymirai/uzu/commit/db288a2d631f5b4b00929ee891cf373f512b899a) aktualizacja `mtl-rs` do 0.5.4 |
| PR | [#97](https://github.com/trymirai/uzu/pull/97), [#796](https://github.com/trymirai/uzu/pull/796), [#1400](https://github.com/trymirai/uzu/pull/1400) |
| unpolar | **brak**: backend Metal w llama.cpp b12110 ma już bariery tylko przy nakładających się zakresach i residency sets; reszta to przepisanie ggml-metal na API Metal 4, a jedyny pomiar dotyczy decode modeli 27–30B |

**Problem.** Każdy dispatch kosztuje pracę CPU w sterowniku: command buffer i enkoder, przypięcie buforów do slotów, kopię stałych (`setBytes`), śledzenie zależności i rezydencji zasobów. Przy decode przebieg modelu to setki małych dispatchy, więc ten narzut ma znaczenie. Do 2026-01 uzu wołało Metal przez crate `metal` 0.32 z gfx-rs.

**Mechanizm.**

1. [#97](https://github.com/trymirai/uzu/pull/97): uzu przechodzi na własne bindingi `mtl-rs` 0.1.0 oparte na objc2 (`metal = { package = "mtl-rs" }`, `block` → `block2`), usuwa aliasy `*Ref` i dodaje `command_buffer_timing.rs`. Kernele i kolejność pracy się nie zmieniają. Interpretacja: własne bindingi pozwoliły potem użyć API Metal 4 (`MTL4CommandQueue`, `MTL4ArgumentTable`, residency set dołączany do kolejki).
2. [#796](https://github.com/trymirai/uzu/pull/796) („Big refactor (metal4 gone out of control)”, 222 pliki). W HEAD (`backends/metal/command_buffer.rs`, `context.rs`):
   - command buffer to `MTL4CommandBuffer` z `MTL4CommandAllocator`; alokatory wracają do `command_allocator_cache` (pojemność 32) i są czyszczone przez `reset()` zamiast tworzone od nowa;
   - jeden `MTL4ComputeCommandEncoder` na command buffer obsługuje dispatche i kopie; stary kod przełączał enkodery compute i blit, kończąc i tworząc enkoder przy każdej zmianie;
   - bufory idą przez `MTL4ArgumentTable` z `set_max_buffer_bind_count(31)`; generator bindingów odrzuca przy budowaniu kernel, który potrzebuje więcej niż 31 slotów;
   - stałe kerneli nie idą przez `setBytes`: są kopiowane do bufora `BumpAllocator::new(256 * 1024, 1)` przypisanego do command buffera i przekazywane adresem;
   - każdy dispatch deklaruje zakresy adresów GPU, które czyta i zapisuje (`Access`). Bariera Dispatch → Dispatch powstaje tylko wtedy, gdy nowy odczyt lub zapis nachodzi na wcześniejszy zapis albo nowy zapis na wcześniejszy odczyt; potem oba zbiory są czyszczone;
   - `MTL4CommandQueue` ma jeden `MTLResidencySet` (początkowa pojemność 1024) dołączony do kolejki, więc bufory stają się rezydentne raz, a nie przy każdym enkoderze;
   - bufory scratch pochodzą z `PoolAllocator` przekazywanego między command bufferami (`allocation_pool`).
3. Ten sam refaktor przebudował wspólne traity `Backend`, z których korzysta backend CPU i później Vulkan; Vulkan używa tej samej reguły barier ([T59](#t59-runtime-vulkan-polityka-pamięci-pipeline-cache-timeline-semaphore-i-dzielenie-pracy-pod-watchdog)). Próba kompilacji pipeline'ów przez `MTL4Compiler` została wycofana ([T37](#t37-rozmiar-metallib-i-czas-budowania-przycinanie-wariantów-kompresja-i-sharding)).

**Efekt.**

- PR #796, komenda `cargo run --release -p cli -- --model '<model>' --message 'Tell me about London' --seed 0`, sprzęt niepodany: „trymirai/Qwen3.6-27B-M | 67.41 t/s | 78.36 t/s | +16.2%”, „trymirai/Qwen3.8-27B-M | 59.49 t/s | 70.39 t/s | +18.3%”, „trymirai/Muse-Glimmer-30B-M | 45.78 t/s | 51.47 t/s | +12.4%” (kolumny: main, metal4, różnica).
- Interpretacja: t/s to najpewniej generowanie. PR zmienia naraz alokatory, bufory, enkoder, bariery i rezydencję, więc zysku nie da się przypisać jednemu elementowi. Prefillu PR nie mierzy.

**Koszty i ograniczenia.** Po wykryciu konfliktu bariera nadal obejmuje cały enkoder (komentarz w kodzie „TODO: more fine grained barriers”). Stałe jednego command buffera mieszczą się w bloku 256 KiB, a kernel może mieć najwyżej 31 buforów. Interpretacja: wymagany jest system z Metal 4, czyli macOS lub iOS 26 i nowsze.

**Jak przenieść do innych silników.** Silnik z własnym backendem Metal może przejąć cztery elementy niezależnie od siebie: residency set dołączony raz do kolejki, śledzenie zakresów adresów z barierą tylko przy konflikcie, stałe w buforze bump zamiast `setBytes` oraz ponowne użycie alokatorów command bufferów. Pierwsze dwa nie wymagają Metal 4. Mierzyć trzeba osobno decode i krótki prefill, bo tam narzut na dispatch waży najwięcej.

**Przydatność dla unpolar.** Brak. Na iOS GPU jest wyłączone. Na Macu backend Metal w b12110 ma już to, co da się przenieść bez Metal 4: współbieżne dispatche z barierą tylko przy nakładających się zakresach (`ggml_mem_ranges`, [raport llama.cpp, T52](ggml-org--llama.cpp.md#t52-wysyłanie-pracy-na-metalu-asynchroniczne-command-buffery-i-współbieżne-dispatche)) i residency sets z heartbeatem ([raport llama.cpp, T55](ggml-org--llama.cpp.md#t55-residency-sets-i-heartbeat-wagi-utrzymywane-w-pamięci-gpu-między-żądaniami)). Zostają `MTL4CommandBuffer`, argument tables i stałe w buforze bump, czyli przepisanie enkodera ggml-metal na nowe API (karta O12). Jedyny pomiar uzu dotyczy decode modeli 27–30B, a unpolar na Macu liczy prefill modelu 0,8B. Interpretacja: jeśli narzut kodowania ma znaczenie, to przy pytaniu (38–80 tokenów), a jego pomiar z przełącznikami b12110 opisuje już krok z T52 w raporcie llama.cpp.

### T16. Alokator pamięci GPU: pule per command buffer, aliasowanie po czasie życia i śledzenie zależności zakresów

![T16: Alokator pamięci GPU: pule per command buffer, aliasowanie po czasie życia i śledzenie zależności zakresów](trymirai--uzu/t16.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`33fa7019bde6`](https://github.com/trymirai/uzu/commit/33fa7019bde63c081aeb0813ba11e54b96b389c5) wprowadzenie: `Allocator`, pule per encoder i `HazardTracker`, [`40708e01a9e4`](https://github.com/trymirai/uzu/commit/40708e01a9e4abb158b7478dddda4eedc4c4ceeb) migracja: pośrednie tensory jako scratch z puli, [`eb93dfcb9484`](https://github.com/trymirai/uzu/commit/eb93dfcb94849494317efdd35494ea29adea1c9f) strojenie: best fit na `BTreeSet` zamiast skanu luk, [`18ccba93e6f7`](https://github.com/trymirai/uzu/commit/18ccba93e6f7e27ba194c94297a828b2edea7496) strojenie: wyrównanie do 64 B i ziarno 8 MiB zamiast 256 MiB, [`c7d29276383d`](https://github.com/trymirai/uzu/commit/c7d29276383df0bfeb6364b9a22fd0d0f2c330be) poprawka: nowa pula w każdym kroku decode, [`2f0737834475`](https://github.com/trymirai/uzu/commit/2f07378344758bba7829baa9a8a1ecd544412a0e) zastąpienie: `PoolAllocator` z klasami potęg dwójki i śledzenie zakresów w enkoderze, [`068b881f9a5a`](https://github.com/trymirai/uzu/commit/068b881f9a5a9f6484225211caa05ccc59ce11e2) poprawka: kolejność alokacji bez fałszywej bariery |
| PR | [#269](https://github.com/trymirai/uzu/pull/269), [#349](https://github.com/trymirai/uzu/pull/349), [#417](https://github.com/trymirai/uzu/pull/417), [#488](https://github.com/trymirai/uzu/pull/488), [#794](https://github.com/trymirai/uzu/pull/794), [#796](https://github.com/trymirai/uzu/pull/796), [#1387](https://github.com/trymirai/uzu/pull/1387) |
| unpolar | **brak**: llama.cpp ma już obie części: ggml-alloc planuje jeden bufor obliczeń według ostatniego użycia tensorów (ciaśniej niż pule uzu), a backend Metal stawia barierę tylko przy nakładaniu się zakresów |

**Problem.** Przed alokatorem każdy pośredni tensor miał jeden bufor o maksymalnym kształcie na cały model (`forward_pass/scratch_buffers.rs` i struktury `*_aux_buffers.rs`). Pamięć była sumą wszystkich buforów, choć większość tensorów żyje przez kilka dispatchy. Interpretacja: uzu koduje kernele wprost do command bufferów, bez grafu znanego przed wykonaniem, więc nie planuje buforów z góry, jak robi to ggml-alloc.

**Mechanizm.**

1. [#269](https://github.com/trymirai/uzu/pull/269): `Allocator` wycina zakresy z dużych buforów (co najmniej 256 MiB) metodą best fit. Każdy `Encoder` ma `AllocationPool`: `allocate_scratch` („valid on gpu timeline only”) może użyć zakresu zwolnionego już w tej puli, `allocate_constant` (widoczne dla CPU) nie może. Zakresy puli wracają dopiero po zakończeniu pracy GPU. `HazardTracker` trzyma zakresy odczytów i zapisów i stawia barierę tylko przy konflikcie (odczyt po zapisie, zapis po zapisie lub po odczycie).
2. [#349](https://github.com/trymirai/uzu/pull/349): `scratch_buffers.rs` znika, a pośrednie tensory dzielą zakresy, gdy ich czasy życia się nie nakładają.
3. [#417](https://github.com/trymirai/uzu/pull/417): best fit jako zapytanie do `BTreeSet<(len, start, end)>` zamiast przebudowy zbioru wolnych zakresów przy każdej alokacji. [#488](https://github.com/trymirai/uzu/pull/488): wyrównanie od 4 do 64 B (wcześniej do 16 384) i minimalny bufor `ALLOCATION_GRANULARITY` 8 MiB zamiast 256 MiB.
4. [#794](https://github.com/trymirai/uzu/pull/794): każdy krok decode dostaje nową pulę zamiast jednej puli na cały strumień. Interpretacja: zakresy wracały dopiero po zwolnieniu puli, więc pula strumienia rosła z każdym tokenem.
5. [#796](https://github.com/trymirai/uzu/pull/796) usunął `allocator.rs`, `range_allocator.rs` i `hazard_tracker.rs`. W HEAD (`backends/common/allocator/`) scratch daje `PoolAllocator`: 32 listy stron według klasy potęgi dwójki. Alokacja bierze stronę z klasy ⌈log₂ rozmiaru⌉ albo tworzy nową o rozmiarze `size.next_power_of_two()`, a zwolnienie oddaje ją do tej klasy. Stałe kernela idą do `BumpAllocator` 256 KiB na command buffer. Śledzenie zakresów jest w enkoderze Metal (`access`, komentarz „TODO: more fine grained barriers”).

**Efekt.**

- PR #1387 (sprzęt niepodany) przydziela scratch zapytań QSA przed indekserem, „so they can't alias the block scores RadixTopK still reads (a false barrier)” ([T49](#t49-qsa-rzadka-attention-blokowa-z-indekserem-i-top-k-bloków)): „Query scratch before indexer: verify -96 us at 4k.”
- Samego alokatora commity i PR nie mierzą; opis #417 to „Ugly code that works”.

**Koszty i ograniczenia.** Aliasowanie działa tylko w jednej puli i tylko dla scratch GPU. Po wykryciu konfliktu bariera obejmuje cały enkoder, więc kolejność alokacji decyduje o barierach (#1387). Interpretacja: w HEAD alokacja zajmuje do prawie dwóch razy więcej niż żąda, a strona wraca tylko do swojej klasy.

**Jak przenieść do innych silników.** Silnik bez grafu znanego z góry może dać każdemu command bufferowi pulę scratch, oddawać zakresy po zakończeniu pracy GPU i stawiać bariery tylko przy nakładaniu się zakresów. Gdy graf jest znany z góry, statyczny plan według ostatniego użycia jest ciaśniejszy.

**Przydatność dla unpolar.** Brak. llama.cpp b12110 ma obie części. ggml-alloc planuje jeden bufor obliczeń według ostatniego użycia tensorów, w dokładnym rozmiarze, bez zaokrąglania do potęgi dwójki: to pozycja „compute buffer 9,9 MB” z ledgera iOS ([raport llama.cpp, T6](ggml-org--llama.cpp.md#t6-alokator-grafu-ggml-alloc-jeden-bufor-obliczeń-planowany-według-ostatniego-użycia-tensorów)). Backend Metal na Macu zapisuje zakresy odczytów i zapisów (`ggml_mem_ranges`) i stawia barierę tylko przy konflikcie ([raport llama.cpp, T52](ggml-org--llama.cpp.md#t52-wysyłanie-pracy-na-metalu-asynchroniczne-command-buffery-i-współbieżne-dispatche)). Na iOS unpolar nie używa GPU, więc nie ma barier GPU do oszczędzenia. Błędy, które uzu naprawiało (bufory po 256 MiB, pula rosnąca w decode), nie mają odpowiednika w buforze rezerwowanym raz na graf. Kandydata do pozycji „allocator 10,0 MB” (zerowane metadane grafu) opisuje [T42](#t42-bufory-scratch-i-tablice-wag-bez-zerowania).

### T17. Rzadkie bufory KV cache: rezerwacja całego kontekstu i mapowanie stron 256 KiB na żądanie

![T17: Rzadkie bufory KV cache: rezerwacja całego kontekstu i mapowanie stron 256 KiB na żądanie](trymirai--uzu/t17.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`bf69b7bba81e`](https://github.com/trymirai/uzu/commit/bf69b7bba81e6002221bf171a4d013297a4f4b1c) przygotowanie: układ KV token-major, [`e32d68a07d1b`](https://github.com/trymirai/uzu/commit/e32d68a07d1b0527b85a60ee5db6b555672a7fcd) wprowadzenie `SparseBuffer`, stert i kolejki MTL4, [`28fed454ee07`](https://github.com/trymirai/uzu/commit/28fed454ee07312050dd0ad2892297640ebfd96f) KV cache na rzadkich buforach, kopie wierszy przez blit, [`571d76717c96`](https://github.com/trymirai/uzu/commit/571d76717c969e8399201b1703c7365499ea4465) domyślny kontekst równy maksimum modelu, [`18ccba93e6f7`](https://github.com/trymirai/uzu/commit/18ccba93e6f7e27ba194c94297a828b2edea7496) strojenie: sterta 8 MiB zamiast 64 MiB, [`b8a82f03b758`](https://github.com/trymirai/uzu/commit/b8a82f03b7581dbe5360b5cdb592de6913b1d590) przepisanie: wspólny alokator stron na kontekst, [`e6399cb15b26`](https://github.com/trymirai/uzu/commit/e6399cb15b26c3e6c0050d508344bfc66237bbdc) poprawka: bez residency set na kolejce sparse |
| PR | [#373](https://github.com/trymirai/uzu/pull/373), [#379](https://github.com/trymirai/uzu/pull/379), [#434](https://github.com/trymirai/uzu/pull/434), [#438](https://github.com/trymirai/uzu/pull/438), [#488](https://github.com/trymirai/uzu/pull/488), [#890](https://github.com/trymirai/uzu/pull/890), [#988](https://github.com/trymirai/uzu/pull/988) |
| unpolar | **częściowa**: na CPU iOS system już przydziela strony przy pierwszym zapisie, ale b12110 zeruje bufor KV (12,6 MB) przy tworzeniu kontekstu; bez zerowania zyskają krótkie elementy, a najdłuższy (957 tokenów) i tak zapełnia prawie cały cache |

**Problem.** Gęsty KV cache ma rozmiar maksymalnego kontekstu od chwili utworzenia, nawet gdy rozmowa ma kilkaset tokenów. Przed [#438](https://github.com/trymirai/uzu/pull/438) uzu miało więc stałe domyślne konteksty (iOS 8192, inne platformy 16384), a benchmarki liczyły minimalny kontekst dla każdego zadania.

**Mechanizm.**

1. [#373](https://github.com/trymirai/uzu/pull/373): układ KV zmieniony z `[num_groups, max_sequence_length, head_dim]` na token-major `[max_sequence_length, num_groups, head_dim]`. Pierwsze N tokenów zajmuje wtedy ciągły prefiks bajtów, więc wzrost kontekstu mapuje ciągły zakres stron („This code allows us to add sparse buffers for kv cache.”).
2. [#379](https://github.com/trymirai/uzu/pull/379): `MetalSparseBuffer` to bufor placement-sparse (Metal: adresy zarezerwowane, strony podpinane osobno) ze stronami 256 KiB ze stert zarządzanych przez pulę kontekstu, mapowany przez osobną `MTL4CommandQueue`.
3. [#434](https://github.com/trymirai/uzu/pull/434): `KVCacheLayer` wybiera `create_sparse_buffer`, gdy `context.sparse_buffers_supported()`. `map_row_range` zamienia zakres wierszy tokenów na zakres stron (`byte_start / page_size .. byte_end.div_ceil(page_size)`) i mapuje K i V; mapowania są grupowane, a `wait_for_pending_sparse_mappings` porządkuje je przed użyciem. Kopie wierszy KV przeszły z `copy_from_slice` na CPU na kopie blit na GPU.
4. [#438](https://github.com/trymirai/uzu/pull/438): `ContextLength::Default` przy rzadkich buforach to pełny kontekst modelu.
5. [#488](https://github.com/trymirai/uzu/pull/488) zmniejszył sterty z 64 MiB do 8 MiB. [#890](https://github.com/trymirai/uzu/pull/890) przepisał całość: jeden `MetalHeaps` na kontekst (256 stron na stertę, czyli znowu 64 MiB). `SparseBuffer::map(until)` tylko rośnie, a drop odmapowuje strony po sygnale shared event. [#988](https://github.com/trymirai/uzu/pull/988) usunął residency set modelu z kolejki sparse.

W HEAD `AttentionState::create_empty` (`mixer/attention/state.rs`) tworzy kody i skale K i V jako rzadkie bufory, gdy urządzenie ma `DeviceCapabilities::SPARSE_BUFFERS`, z pojemnością `max_prefix_elements + ATTENTION_SUFFIX_CAPACITY` (4096). `prepare` przed każdym przebiegiem mapuje bajty dla `prefiks + sufiks` wierszy. Skale INT8 leżą w kolejności kafelków kluczy, żeby rosły tak samo jak kody ([T13](#t13-kv-cache-w-int8-wiersze-obrócone-hadamardem-skale-bf16-na-wiersz-i-kafelki-pod-mma)).

**Efekt.**

- PR #434 (`cargo instruments --template 'Game Memory'`, przykład `quick_start`, sprzęt niepodany), „Allocations, GiB” main → branch: „gemma-3-1b-it | ~4.28 | ~4.28”, „Llama-3.2-1B-Instruct | ~4.03 | ~3.52”, „Qwen3-0.6B | ~4.20 | ~2.24”, „Qwen3-8B | ~19.70 | ~17.70”, „Qwen3-14B | ~32.10 | ~29.80”. Wyniki wydajności są tylko na zrzucie ekranu.
- PR #988: „Remove the model residency set from the sparse queue, avoiding a ~3-second prefill stall on base M5.” Przyczyna wg PR: przy braku zapasu pamięci wired sterownik usuwał i odbudowywał mapowania GPU.

**Koszty i ograniczenia.** Wymaga GPU z placement-sparse (Metal 4); bez tego bufory są gęste i pełnej wielkości. Ziarno mapowania to 256 KiB na bufor. Interpretacja: pamięć fizyczna rośnie skokami o całą stertę (64 MiB), bo nowa sterta powstaje, gdy zabraknie wolnych stron. Mapowanie idzie osobną kolejką zsynchronizowaną z obliczeniami. Domyślny kontekst równy maksimum modelu jest bezpieczny tylko dlatego, że niezmapowane strony nic nie kosztują. Residency set na kolejce sparse dawał kilkusekundowe przestoje.

**Jak przenieść do innych silników.** Zarezerwować przestrzeń adresową na cały kontekst i przydzielać strony w miarę wzrostu. Warunek: układ token-major (i skale w tej samej kolejności), żeby pierwsze N tokenów było ciągłym prefiksem. Na CPU robi to system: pamięć anonimowa (`mmap`, `vm_allocate`) dostaje stronę fizyczną przy pierwszym zapisie, o ile silnik nie wyzeruje bufora przy tworzeniu.

**Przydatność dla unpolar.** Częściowa. Na Macu KV `qwen35` jest gęstym buforem Metal, ale pamięć nie jest tam ograniczeniem (330,6 MB przy limicie 730 MB). Na iOS bufor KV z `ggml_aligned_malloc` to w b12110 `vm_allocate`, więc to, co uzu robi rzadkimi buforami, system robi sam. Znosi to jedno wywołanie: `llama_memory_bufs::emplace` (`src/llama-memory.cpp`) robi `ggml_backend_buffer_clear(buf, 0)` („initialize the buffer to avoid NaNs in the padding”), a na CPU to `memset`. Całe 12,6 MB jest więc brudne i liczy się do `phys_footprint` od utworzenia kontekstu. Interpretacja: bez tego `memset` strony KV wchodziłyby do footprintu w miarę zapisu komórek. Element ze stanem 256 tokenów i pytaniem 60 tokenów zajmuje ok. 316 z 1 024 komórek, czyli ok. 3,9 MB zamiast 12,6 MB (więcej, jeśli odczyt dopełnienia `n_kv` do 256 komórek dotyka nowych stron). Najdłuższy element (957 tokenów) zapełnia prawie cały cache, więc margines najgorszego przypadku się nie zmienia, a raz zapisane strony zostają do zwolnienia kontekstu. Kroki:

1. W kopii b12110 (karta O12) pominąć `ggml_backend_buffer_clear` w `llama_memory_bufs::emplace` dla świeżego bufora CPU na Apple: strony z `vm_allocate` są zerowe, więc zawartość jest identyczna. Sprawdzić, że `BasalRuntime` czyści pamięć przez `llama_memory_clear(mem, false)` albo `seq_rm`, bo `clear(true)` znowu zeruje cały bufor.
2. Na iPhone Air zmierzyć trzy świeże procesy osobno dla elementu ze stanem 256 tokenów i dla najdłuższego: pik `phys_footprint`, ms na element, odczyty (powinny być identyczne ze stockowym b12110, limit 0,01).
3. O wykorzystaniu marginesu (karta O10) decyduje wynik dla najdłuższego elementu; zysk krótkich elementów obniża tylko ich własny footprint i pierwszy element świeżego procesu (karta O13).

### T18. Decision models: klasyfikacja w jednym przebiegu z readoutem tylko dla kodów odpowiedzi

![T18: Decision models: klasyfikacja w jednym przebiegu z readoutem tylko dla kodów odpowiedzi](trymirai--uzu/t18.svg)

| | |
| --- | --- |
| Kategoria | `sampling-output` |
| Commity | [`c0c6a0858648`](https://github.com/trymirai/uzu/commit/c0c6a085864807722e45f0d55c0576b98407a717) pokrewny mechanizm: GatherGemv, readout dla listy tokenów, [`d1b906462267`](https://github.com/trymirai/uzu/commit/d1b9064622677650253fb26c8300cd7fba38e026) wprowadzenie w silniku, [`e4f5aa5432df`](https://github.com/trymirai/uzu/commit/e4f5aa5432df4490a94aaeac5922eaf58b6de17e) renderowanie promptu i API sesji, [`a1713f31ebf8`](https://github.com/trymirai/uzu/commit/a1713f31ebf84432db69358867f71646aa79f5e5) CLI i serwer, [`a262d2fa9269`](https://github.com/trymirai/uzu/commit/a262d2fa9269d1fcac13a9690a03d0e273003e94) metryki i `bench decision`, [`e0c405cefe2f`](https://github.com/trymirai/uzu/commit/e0c405cefe2fd4388cf723611bc81a4cd86a2706) opis API |
| PR | [#619](https://github.com/trymirai/uzu/pull/619), [#1031](https://github.com/trymirai/uzu/pull/1031), [#1032](https://github.com/trymirai/uzu/pull/1032), [#1039](https://github.com/trymirai/uzu/pull/1039), [#1053](https://github.com/trymirai/uzu/pull/1053), [#1064](https://github.com/trymirai/uzu/pull/1064) |
| unpolar | **częściowa**: to dokładnie obciążenie unpolar (stan, pytanie, softmax z temperaturą po kodach), ale llama.cpp już liczy LM head tylko dla ostatniej pozycji, więc readout ograniczony do kodów oszczędza tylko odczyt 40 000 × 1 024 wag Q8_0 na pytanie i wymaga patcha |

**Problem.** Klasyfikacja tekstu modelem językowym przez generowanie odpowiedzi kosztuje prefill promptu, readout na cały słownik (projekcja ukrytego stanu na logity wszystkich tokenów), sampling i co najmniej jeden krok decode. Odpowiedź to jednak wybór z kilku znanych kodów, więc potrzebne są tylko ich logity na ostatniej pozycji promptu.

**Mechanizm.** uzu dodało w PR #1031 osobny typ modelu, decision model: checkpoint modelu dekodera z konfiguracją `DecisionModelConfig { decoder_config, generation_config, decision: DecisionConfig { codes, temperature } }` (`config/model/decision_model.rs`).

1. Readout ma tyle wierszy, ile kodów odpowiedzi. `Decision::new` (`encodable_block/decision.rs` w HEAD) ładuje `embedding/output_embedding` przez `LinearMatmul::load(model_dim, config.decision.codes.len() as u32, ...)`, a nie macierz o rozmiarze słownika. Interpretacja: eksporter checkpointu zapisuje tylko wiersze tokenów-kodów, więc obcięcie readoutu jest częścią pliku modelu, a nie wyborem w czasie działania.
2. `Decision::encode` („Runs the whole prompt in one stateless pass and returns the `[1, answer_count]` logits of its last token”) robi lookup embeddingów, przepuszcza wszystkie tokeny przez wszystkie warstwy (`Transformer::encode` z `output_range = token_count - 1..token_count` i `state = None`), liczy normę wyjściową tylko dla ostatniego wiersza i mnoży go przez readout. Wynik to logity f32 kopiowane do bufora hosta. Ciało modelu działa w BF16, a wyjście transformera i readout w F32 (`Decision::new(DataType::BF16, DataType::F32, ...)`); d1b906462267 przywraca w tym celu wariant GEMV f32 („Restore f32 matmuls”).
3. `DecisionModel::probabilities(input, option_count)` (`engine/decision_model.rs`) bierze pierwsze `option_count` logitów, dzieli je przez `temperature` i liczy softmax na CPU (z odjęciem maksimum).
4. Sesja (`nagare/src/decision/session.rs`, PR #1032) renderuje każde pytanie szablonem czatu modelu jako jedną wiadomość użytkownika ze `state` i pytaniem, a potem liczy pytania po kolei. Każde pytanie to osobny, bezstanowy przebieg `state + question`, więc tekst `state` jest liczony od nowa dla każdego pytania; KV cache ani stanu nie ma czego reużyć.
5. API (PR #1032, #1064): `Choice` (1 do 255 opcji, wygrywa opcja o największym prawdopodobieństwie, przy remisie pierwsza), `Score` (2 do 10 poziomów, wynik to wartość oczekiwana Σ poziom × p) i `YesNo` (prawdopodobieństwo opcji 1). PR #1053 dodał pomiar czasu prefillu, pamięci i energii oraz komendę `bench decision`.

Pokrewny mechanizm z PR #619 (GatherGemv) liczy readout dla listy wybranych tokenów: GEMV czyta wiersz `gather_indices[...]` zamiast kolejnego wiersza macierzy. W HEAD używa go tylko drafter Weaver ([T9](#t9-weaver-drzewo-draftów-z-uczonym-re-rankingiem-confidence-head-i-kształtami-drzewa-per-urządzenie)) dla puli kandydatów; decision models z niego nie korzystają, bo ich readout jest obcięty już w pliku.

**Efekt.** Commity i PR nie podają pomiarów. Przykład z README (e0c405cefe2f) pokazuje tylko licznik tokenów jednego zapytania: `"usage": {"input_tokens": 374, "output_tokens": 0}`. Interpretacja: zysk wobec generowania to brak pętli decode i samplingu oraz readout o rozmiarze liczby kodów zamiast słownika (dla Qwen3.5 248 320 wierszy); cały prefill zostaje.

**Koszty i ograniczenia.** Zestaw kodów jest zapisany w checkpoincie, więc nowe kody wymagają nowego eksportu. Brak reużycia prefiksu: przy N pytaniach do tego samego `state` uzu liczy prefill `state` N razy. Cały prompt idzie w jednym command buffer, bez dzielenia prefillu na kawałki, więc bufor aktywacji rośnie z długością promptu. Readout w F32 kosztuje więcej pamięci niż BF16, ale chroni precyzję prawdopodobieństw.

**Jak przenieść do innych silników.** Potrzebne są trzy rzeczy: wyjście tylko dla ostatniej pozycji (większość silników już to ma), macierz readoutu z wierszami tylko dla kodów (przy tied embeddings wystarczy skopiować te wiersze z tablicy embeddingów przy ładowaniu albo przy eksporcie) i softmax z temperaturą po logitach kodów. Silnik, który obsługuje kilka pytań do jednego tekstu, powinien dodać do tego kopię stanu po prefillu wspólnego prefiksu, której uzu nie ma. Podobny mechanizm ma LiteRT-LM ([raport LiteRT-LM, T31](google-ai-edge--litert-lm.md#t31-decision-engine-odpowiedzi-z-prawdopodobieństw-etykiet-opcji-bez-generowania)). LiteRT-LM liczy wspólny prefiks pytań raz (tylko dla modeli bez stanu rekurencyjnego), ale logity i softmax obejmują cały słownik; uzu robi odwrotnie: obcina readout w pliku modelu, a wspólnego tekstu nie reużywa.

**Przydatność dla unpolar.** Częściowa. To najbliższy unpolar mechanizm w katalogu: jedno przejście bez generowania, softmax po logitach kodów opcji z temperaturą, wynik jako prawdopodobieństwa. unpolar ma już dwie części, których uzu nie ma albo ma gorzej: llama.cpp b12110 liczy normę i LM head tylko dla ostatniego wiersza, a stan elementu jest liczony raz i kopiowany dla pytania (`llama_memory_seq_cp`), podczas gdy uzu liczy `state` od nowa dla każdego pytania. Brakuje tylko readoutu ograniczonego do kodów. Na iPhonie LM head `pico-t` to 40 000 × 1 024 wag Q8_0, czyli 43,52 MB zmapowanej macierzy (`token_embd`, tied) czytanej przy każdym pytaniu. Interpretacja: przy c ≈ 225 do 270 ms na pytanie samo mnożenie to mały ułamek czasu; zysk może być większy w pierwszym elemencie świeżego procesu (karta O13), gdy te strony trzeba dopiero wczytać z pliku. Pik `phys_footprint` się nie zmieni, bo czyste strony zmapowanego pliku do niego nie wchodzą. Kroki:

1. Na iPhone Air w trzech świeżych procesach zmierzyć czas węzła `result_output` (profil per op przez callback `cb_eval`) osobno dla pierwszego elementu i dla kolejnych.
2. Jeśli udział przekracza ok. 1% czasu elementu: patch llama.cpp w ramach karty O12. Przy ładowaniu skopiować wiersze kodów opcji z `token_embd` do małego tensora Q8_0 (liczba kodów × 1 024), a w grafie `qwen35` mnożyć przez niego zamiast przez `model.output`, gdy `BasalRuntime` poda listę kodów. Wartości wag się nie zmieniają, więc model nadal jest dozwoloną pochodną.
3. Porównać ms na element i odczyty ze stockowym b12110 na tym samym urządzeniu (limit 0,01). Interpretacja: te same wiersze i ten sam iloczyn Q8_0 powinny dać identyczne logity kodów.

### T19. Własne kernele Metal zamiast MPSGraph

![T19: Własne kernele Metal zamiast MPSGraph](trymirai--uzu/t19.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`76a04421d803`](https://github.com/trymirai/uzu/commit/76a04421d803b1850031579102e8e42a8e6729f2) wprowadzenie: hybryda MPSGraph i kerneli Metal, [`f92428a04031`](https://github.com/trymirai/uzu/commit/f92428a040316f802c23f69a659e35ed94d48f3c) dostosowanie do nowego API mpsgraph-rs, [`12e103b34623`](https://github.com/trymirai/uzu/commit/12e103b346239a46df1b2933899012a3188cc2f6) kwantyzowane warstwy liniowe na własnych kernelach, [`cc8f1240f438`](https://github.com/trymirai/uzu/commit/cc8f1240f438fd0e48a06d86ac22e6bbcd1195dc) usunięcie MPSGraph: warstwy pełnej precyzji na kernelach GEMM i GEMV |
| PR | brak numeru PR (76a04421d803), [#19](https://github.com/trymirai/uzu/pull/19), [#25](https://github.com/trymirai/uzu/pull/25), brak numeru PR (cc8f1240f438) |
| unpolar | **brak**: backend Metal w llama.cpp od początku używa własnych kerneli, MPSGraph nie ma w nim czego zastąpić, a na iOS unpolar nie używa GPU |

**Problem.** MPSGraph to grafowy framework Apple (README uzu: „a low-level API beneath CoreML with ANE access”). Graf sam układa harmonogram mnożenia, więc silnik nie może dostroić kernela GEMV dla decode ani wybrać sposobu dekwantyzacji. Pierwsza wersja uzu liczyła w MPSGraph wszystkie warstwy liniowe.

**Mechanizm.**

1. [`76a04421d803`](https://github.com/trymirai/uzu/commit/76a04421d803b1850031579102e8e42a8e6729f2) (2025-07-05), hybryda. Każda warstwa liniowa (projekcja QKV, projekcja wyjścia, MLP, embedding i readout) to osobny MPSGraph z `forward_pass/transformer_layer.rs` (`linear_block`, `mlp_block`), skompilowany raz dla dynamicznego wymiaru batcha `[-1, model_dim]`. `mpsgraph_block.rs` koduje skompilowany `Executable` do wspólnego `MPSCommandBuffer`, a `set_enable_commit_and_continue` pozwala MPSGraph wysłać część pracy i kodować dalej. Attention, RMSNorm, RoPE, zapis do KV cache, kopie i sampling to ręcznie pisane kernele Metal. Kwantyzowana warstwa (`graph/linear.rs`) ładuje wagi U4, zero-pointy i skale jako stałe grafu, woła `dequantize_with_scale_tensor_and_zero_point_tensor`, a potem `matmul`. Interpretacja: jeśli MPSGraph tego nie łączy, każde wywołanie dekwantyzuje całą macierz wag. Opcja `BlockDevice::Ane` istniała, ale `CompilationConfig::default()` wybierał GPU.
2. [#25](https://github.com/trymirai/uzu/pull/25) (2025-09-01): `qkv_projection`, `out_projection` i `mlp` zmieniają typ z `MPSGraphBlock` na `Box<dyn EncodableWithState>`. Kwantyzowane warstwy liczy `QuantizedLinearKernelBlock`: `qmm` dla batchy, `qmv` dla jednego wiersza, F16 i BF16, grupy 64 i 128, tylko int4; MLP to fused `MlpGateActMulEncodable`. Układ kerneli pochodzi z MLX ([T3](#t3-afiniczna-kwantyzacja-grupowa-wag-skala-z-biasem-lub-zero-pointem-wariant-symetryczny-i-grupa-16)).
3. [`cc8f1240f438`](https://github.com/trymirai/uzu/commit/cc8f1240f438fd0e48a06d86ac22e6bbcd1195dc) (2026-01-18, merge wydania 0.1.7): usuwa `forward_pass/mpsgraph_block.rs` i `graph/{common,embedding,linear,mlp,mod}.rs`. Warstwy pełnej precyzji przechodzą na `kernel/matmul/{gemm,gemv,split_k}` z nagłówkami „steel” z MLX i wariantem `steel_gemm_nax.metal` (feature `metal-nax`). Od tego commitu w drzewie nie ma żadnego pliku MPSGraph. Dalszy rozwój tych kerneli to [T1](#t1-jeden-kernel-gemm-prolog-wag-rdzeń-mma-i-transformacja-wyjścia), [T4](#t4-zunifikowany-gemv-dla-decode-jedno-źródło-dla-wag-pełnej-precyzji-i-kwantyzowanych-oraz-tablice-strojenia) i [T2](#t2-gemm-na-jednostkach-macierzowych-m5-mxu-przez-metal-performance-primitives).

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Silnik bierze na siebie każdy kształt, typ danych i generację GPU. Stąd później DSL kerneli z wariantami ([T36](#t36-specjalizacja-kerneli-przez-function-constants-w-dsl-kerneli)), problem rozmiaru metallib i czasu budowania ([T37](#t37-rozmiar-metallib-i-czas-budowania-przycinanie-wariantów-kompresja-i-sharding)) oraz strojenie per urządzenie ([T39](#t39-strojenie-per-urządzenie-od-devicetier-i-deviceprofile-do-reguł-z-liczby-rdzeni-i-flagi-mxu)). Ścieżka do ANE przez MPSGraph znikła razem z frameworkiem.

**Jak przenieść do innych silników.** Migracja z grafowego frameworka może iść warstwami: najpierw warstwy liniowe, bo zajmują większość czasu, a framework obsługuje formaty kwantyzowane tylko przez dekwantyzację; reszta grafu zostaje we frameworku, dopóki własne kernele jej nie pokryją. Każdą zamianę trzeba mierzyć osobno względem frameworka; commity uzu takich pomiarów nie zawierają.

**Przydatność dla unpolar.** Brak. Backend Metal w llama.cpp ma własne kernele, w tym mnożenia Q8_0 i całe wykonanie grafu na GPU ([raport llama.cpp, T50](ggml-org--llama.cpp.md#t50-backend-metal-cały-graf-na-gpu-apple-i-bufory-współdzielone-bez-kopii-wag), [T51](ggml-org--llama.cpp.md#t51-mnożenia-macierzy-na-metalu-simdgroup-mul_mm-few-row-mma-mat-vec-i-kernele-q8_0)), więc nie ma tu czego przenosić. Na iOS unpolar liczy tylko na CPU, a ANE i Core ML są wykluczone. Interpretacja: przypadek uzu potwierdza tylko, że droga przez MPSGraph nie była trwała, co zgadza się z wyborem llama.cpp.

### T20. Rekurencja Gated DeltaNet ze stanem w rejestrach: prefill token po tokenie i fused krok decode

![T20: Rekurencja Gated DeltaNet ze stanem w rejestrach: prefill token po tokenie i fused krok decode](trymirai--uzu/t20.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`98304ccf0a10`](https://github.com/trymirai/uzu/commit/98304ccf0a10d5f2c9eb75352e57ede14bbe76bf) wprowadzenie: kernele prefill i decode dla Qwen3.5, [`85f64ef14334`](https://github.com/trymirai/uzu/commit/85f64ef1433463d3650c8682d9ea4e0136eddbf5) strojenie: 4 wiersze stanu na simdgroup, stan f32, odczyty koalescencyjne w decode, [`3e194a193eff`](https://github.com/trymirai/uzu/commit/3e194a193efff6ef35406f5bef62f10632418818) strojenie: ręczne rozwinięcie pętli, stan zostaje w rejestrach, [`65cd1cdcf2de`](https://github.com/trymirai/uzu/commit/65cd1cdcf2dec7d517ac60e6aa8ff688d063567d) port Vulkan prefillu, [`ff22c759bb3b`](https://github.com/trymirai/uzu/commit/ff22c759bb3b7317f917f55b92f12440533c9107) port Vulkan decode |
| PR | [#299](https://github.com/trymirai/uzu/pull/299), [#474](https://github.com/trymirai/uzu/pull/474), [#489](https://github.com/trymirai/uzu/pull/489), [#1185](https://github.com/trymirai/uzu/pull/1185), [#1186](https://github.com/trymirai/uzu/pull/1186) |
| unpolar | **wysoka**: op CPU `GATED_DELTA_NET` w b12110 robi na każdy token i głowę cztery osobne przejścia po stanie 64 KiB, a uzu przeprowadza wiersz stanu przez wszystkie kroki naraz; ta zmiana kolejności pętli przenosi się do llama.cpp bez nowych buforów i bez zmiany arytmetyki |

**Problem.** W warstwie Gated DeltaNet każdy token robi na stanie S każdej głowy (Dv × Dk = 128 × 128) pięć kroków: zanik `S *= decay`, odczyt `S·k`, `delta = β(v − S·k)`, aktualizację rzędu 1 `S += k·delta` i wyjście `S·q`. Tokeny zależą od siebie, więc prefill to pętla po tokenach. Interpretacja: jeśli stan wraca do pamięci po każdym kroku, koszt wyznacza raczej ruch 64 KiB na głowę i token niż arytmetyka.

**Mechanizm.**

1. [#299](https://github.com/trymirai/uzu/pull/299): prefill to `DeltaNetPrefillPrep` (normy L2 q i k, `q *= 1/sqrt(Dk)`, β = sigmoid, zanik `exp(-exp(a_log)·softplus(a + dt_bias))`, f32 na token), `DeltaNetPrefill` (rekurencja) i `DeltaNetNormGate` ([T22](#t22-norm-gate-gated-deltanet-w-prefillu-jedna-simdgroup-na-głowę)). Stan `[Hv, Dv, Dk]` ciągły wzdłuż Dk. Jedna simdgroup na (głowa v, wiersz dv); każdy lane trzyma 4 elementy wiersza w rejestrach przez całą sekwencję i liczy wszystkie pięć kroków z redukcjami `simd_sum`.
2. [#474](https://github.com/trymirai/uzu/pull/474): `DV_PER_SIMDGROUP 4`, czyli simdgroup trzyma 4 wiersze jako `float4 s[4]`, a każdy odczyt q i k obsługuje 4 wiersze („Improve Prefill kernel (increase compute intensity)”). 128 wątków na threadgroup, stan w f32, aktywacje w bf16.
3. [#489](https://github.com/trymirai/uzu/pull/489): ręczne rozwinięcie, bo „METAL_PRAGMA_UNROLL is ignored under metal4.0 -O2, so a loop over s[i] keeps the array in an alloca and reloads it every token”.
4. Decode `DeltaNetUpdate` (`gdn/update.metal`) to jeden kernel na token: normy, β, zanik, reguła delta, RMSNorm i bramka. Od #474 simdgroup na wiersz dv, lane `l` czyta `dk = l + 32·i` (ciągłe 128 bajtów). Jedno przejście po wierszu daje oba iloczyny `S·k` i `S·q`, wyjście to `o_i = decay * sq_acc + delta_i * kq_dot`, a zapis to `decay * s[i] + k[i] * delta_i`.

W HEAD `gdn/prefill.metal` liczy cały prefill na GPU sprzed M5 i sufiksy krótsze niż 96 tokenów na M5 (dłuższe: [T5](#t5-chunked-prefill-gated-deltanet-w-postaci-wyut-na-jednostkach-macierzowych)). Referencja CPU (`cpu/kernel/gdn/prefill.rs`) jest skalarna.

**Efekt.**

- PR #489 (skompilowany Metal IR, bez czasu i sprzętu): „`alloca` (state in memory) 1 → 0”, „per-token `load <4 x float>` 10 → 6”, „branches (`br`) 14 → 5”.
- PR #1402 („mxu devices”, model niepodany) podaje czasy tego kernela: „96 | 349 µs”, „128 | 464 µs”, „191 | 689 µs”, czyli wzrost liniowy z liczbą tokenów.

**Koszty i ograniczenia.** Praca O(Dk·Dv) na token i głowę, szeregowo po tokenach, bez jednostek macierzowych. Tylko `HEAD_K_DIM = 128`. Decode ma tylko `num_v_heads` threadgroup na warstwę. Interpretacja z notatek: stan f32, wybrany dla dokładności, podwaja ruch pamięci wobec bf16.

**Jak przenieść do innych silników.** Przenośna jest obserwacja algorytmiczna: wiersz j stanu zależy tylko od siebie i od wartości tokenu (k, q, β, zanik, v_j). Można więc (a) przeprowadzić wiersz przez wszystkie kroki przed następnym, (b) liczyć kilka wierszy naraz, żeby k i q czytać raz na kilka wierszy, (c) użyć tożsamości `o = decay·(S·q) + delta·(k·q)`, która w kernelu decode uzu daje jedno czytanie i jeden zapis wiersza na token. Specyficzne dla Metalu są lanes po Dk z `simd_sum`, trzymanie wierszy w rejestrach przez całą pętlę tokenów i rozwinięcia pod kompilator Metal 4.

**Przydatność dla unpolar.** Wysoka. W b12110 `ggml_compute_forward_gated_delta_net_one_chunk` (`ggml-cpu/ops.cpp`) robi dla każdego tokenu i głowy `ggml_vec_scale_f32` całego stanu, potem 128 × `ggml_vec_dot_f32` (S·k), 128 × `ggml_vec_mad_f32` i 128 × `ggml_vec_dot_f32` (S·q), czyli cztery przejścia po 64 KiB, 4 odczyty i 2 zapisy na element stanu ([raport llama.cpp, T43](ggml-org--llama.cpp.md#t43-fused-gated_delta_net-jeden-op-na-warstwę-gated-deltanet-zamiast-podgrafu)). Każdy z tych kroków dla wiersza j używa tylko wiersza j, więc punkt (a) to te same wywołania w tej samej kolejności na wierszu, bez nowych buforów, z wynikiem identycznym bit w bit. Punkt (c) daje 2 odczyty i 1 zapis na element, a (b) rzadziej czyta k i q; (c) zmienia zaokrąglenia. Interpretacja: ile to da, zależy od tego, czy stan głowy z k i q mieści się w L1D rdzenia A19; notatki tego nie podają, a uzu nie podaje czasów. Na Macu kernel Metal llama.cpp też trzyma wiersz stanu w rejestrach, ale jeden na simdgroup, więc k i q czyta osobno dla każdego wiersza; 4 wiersze na simdgroup z #474 to możliwy patch dla Maca. Kroki (karta O08):

1. Na iPhone Air zmierzyć profilem per op udział `GATED_DELTA_NET` w ms na element.
2. W kopii b12110 (karta O12) przestawić pętle w ścieżce `K == 1`: dla wiersza j skalowanie, iloczyn z k, delta, aktualizacja, iloczyn z q. Sprawdzić, że wyjście opu jest identyczne ze stockowym na tych samych wejściach. Trzy świeże procesy: ms na element, pik `phys_footprint` (bez zmian), odczyty identyczne.
3. Potem wariant (b)+(c): jedno przejście z dwoma iloczynami i 4 wiersze naraz; te same pomiary, odczyty w granicy 0,01. Wynik porównać z formą blokową z [T5](#t5-chunked-prefill-gated-deltanet-w-postaci-wyut-na-jednostkach-macierzowych).

### T21. Causal conv1d w prefillu Gated DeltaNet: pakowanie brzegów i równoległy skan kafelków

![T21: Causal conv1d w prefillu Gated DeltaNet: pakowanie brzegów i równoległy skan kafelków](trymirai--uzu/t21.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`98304ccf0a10`](https://github.com/trymirai/uzu/commit/98304ccf0a10d5f2c9eb75352e57ede14bbe76bf) wprowadzenie: `Conv1dPack` kopiuje stan i całe wejście do bufora z dopełnieniem, wątek na (token, kanał), [`85f64ef14334`](https://github.com/trymirai/uzu/commit/85f64ef1433463d3650c8682d9ea4e0136eddbf5) strojenie: wagi, bias, stan i bufor w f32, [`e744e7cf4dc5`](https://github.com/trymirai/uzu/commit/e744e7cf4dc52e14f127d201aa04d24efb07a0c7) zastąpienie: pakowane tylko 3 wiersze na kafelek, 16 kafelków liczonych w miejscu |
| PR | [#299](https://github.com/trymirai/uzu/pull/299), [#474](https://github.com/trymirai/uzu/pull/474), [#978](https://github.com/trymirai/uzu/pull/978) |
| unpolar | **częściowa**: ten sam algorytm (okno czytane wprost z wejścia, SiLU w tym samym przejściu, nowy stan z ostatnich 3 wejść) zastąpiłby w 18 warstwach GDN `qwen35` transponowany concat [3+T, 6144], skalarny `SSM_CONV` i osobne `SILU`, ale to mała część pracy warstwy, a jej udziału w czasie elementu nikt nie zmierzył |

**Problem.** Przed rekurencją warstwa Gated DeltaNet liczy na kanałach q, k i v z `in_proj` przyczynową konwolucję głębokościową z jądrem 4 i SiLU. Token potrzebuje 3 poprzednich wejść; pierwsze 3 tokeny prefillu biorą je ze stanu konwolucji poprzedniego chunka. Pierwsza wersja ([#299](https://github.com/trymirai/uzu/pull/299)) kopiowała stan i wszystkie wejścia sufiksu do bufora z dopełnieniem `[state_stride + suffix, row_stride]` (od #474 w f32), a `DeltaNetConvScan` uruchamiał wątek na parę (token, kanał), który czytał 4 wartości z tego bufora. Każde wejście było więc kopiowane raz i czytane cztery razy.

**Mechanizm.** [#978](https://github.com/trymirai/uzu/pull/978), w HEAD `gdn/conv_pack.metal`, `gdn/conv_scan.metal` i `encodable_block/mixer/delta_net.rs::encode_flat`:

1. Sufiks dzielony jest na najwyżej `CONV_TILES = 16` kafelków po `max(⌈suffix/16⌉, CONV_MIN_TILE_TOKENS = 16)` tokenów; co najmniej `kernel_size − 1 = 3` tokeny na kafelek to warunek poprawności.
2. `DeltaNetConvPack` zapisuje do `packed [kafelki, 3, conv_dim]` (f32) tylko 3 wiersze przed każdym kafelkiem; kafelek 0 dostaje stan konwolucji. Te wiersze trzeba ocalić, bo skan nadpisuje `in_proj` w miejscu.
3. `DeltaNetConvScan`: wątek dostaje 8 kanałów jednego kafelka, trzyma w rejestrach 4 × 8 wag, bias i okno `[4][8]` zaczęte z `packed`, czyta wiersze po 4 naraz wektorami `vec4`, liczy `causal_conv_silu` (4 × `fma` i SiLU) i zapisuje wynik w miejscu. Ostatni kafelek zapisuje 3 ostatnie wejścia jako nowy stan.

Wymagania: `kernel_size` 4 („`kernel_size` must be 4”) i `total_proj_dim % 8 == 0`. Referencja CPU uzu przeszła na ten sam podział, Vulkan ma port (`vulkan/kernel/gdn/conv_*.slang`). Decode używa osobnego `DeltaNetConvUpdate`.

**Efekt.**

- PR #978: „Conv: `DeltaNetConvPack` copies only each tile's 3 previous rows; `DeltaNetConvScan` runs 16 tiles in place with a register window. 460 → 47 µs (T=1024).” Sprzęt dla tej linii niepodany.
- Ten sam PR, łącznie ze zmianami z [T5](#t5-chunked-prefill-gated-deltanet-w-postaci-wyut-na-jednostkach-macierzowych): „E2E (M5 Max, Qwen3.8-27B-M): prefill −2.6 % @30k, −3.5 % @102k”.

**Koszty i ograniczenia.** Tylko jądro 4. Praca w miejscu wymaga osobnego dispatchu pakowania. Równoległość po tokenach jest ograniczona do 16 kafelków, po kanałach do `conv_dim / 8` wątków.

**Jak przenieść do innych silników.** Przenośny algorytm: (a) bez materializowania kopii wejścia z historią: okno to 3 zapisane wiersze plus kolejne wiersze wejścia, (b) SiLU w tym samym przejściu, (c) nowy stan to 3 ostatnie wejścia, (d) kafelki tokenów są niezależne, gdy znają swoje 3 poprzednie wiersze. Specyficzne dla Metalu są: nadpisywanie `in_proj` w miejscu (stąd pakowanie), 16 kafelków dla zapełnienia GPU, 8 kanałów na wątek z `vec4` i okno w rejestrach.

**Przydatność dla unpolar.** Częściowa. W b12110 `qwen35` robi to tak jak pierwsza wersja uzu: `build_conv_state` (`src/models/delta-net-base.cpp`) materializuje `ggml_concat(conv_states, ggml_transpose(qkv_mixed))` [3+T, 6144] w F32, kopiuje jego ostatnie 3 kolumny do cache, `ggml_ssm_conv` liczy skalarnie z podziałem kanałów między wątki, a `ggml_silu` przechodzi po wyniku osobno ([raport llama.cpp, T45](ggml-org--llama.cpp.md#t45-ssm_conv-i-ssm_scan-rekurencja-mamby-w-jednym-opie-równe-podziały-ubatcha-i-konwolucja-na-cpu)). Port na CPU to kernel, który czyta `qkv_mixed` w układzie token-major (kanały ciągłe, więc NEON po 4 kanałach), pierwsze 3 wiersze bierze ze stanu, liczy SiLU od razu i zapisuje 3 ostatnie wejścia do cache. Zastępuje `CONCAT`, `SSM_CONV`, `SILU` i kopię stanu. Kafelki tokenów i pakowanie nie są na CPU potrzebne: 6144 kanały wystarczą dla 4 wątków, a wyjście jest osobnym tensorem. Interpretacja: konwolucja to 4 mnożenia na kanał i token, ok. 1,6 mln na warstwę przy ubatchu 64 tokenów, więc zysk może dać głównie usunięcie kopii [3+T, 6144] i osobnego przejścia SiLU. Kroki (karta O08):

1. Na iPhone Air zmierzyć profilem per op `CONCAT`, `SSM_CONV`, `SILU` i `CPY` w warstwach GDN.
2. Jeśli razem przekraczają ok. 1% czasu elementu (próg roboczy): w kopii b12110 (karta O12) dodać opisany kernel z sumą w kolejności `ggml_ssm_conv`. Trzy świeże procesy: ms na element, pik `phys_footprint` (bufor obliczeń może zmaleć o concat), odczyty w granicy 0,01 od stockowego b12110.

### T22. Norm-gate Gated DeltaNet w prefillu: jedna simdgroup na głowę

![T22: Norm-gate Gated DeltaNet w prefillu: jedna simdgroup na głowę](trymirai--uzu/t22.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`98304ccf0a10`](https://github.com/trymirai/uzu/commit/98304ccf0a10d5f2c9eb75352e57ede14bbe76bf) wprowadzenie: `DeltaNetNormGate`, RMSNorm z wagą i bramką w jednym kernelu, [`0b8068ae20ea`](https://github.com/trymirai/uzu/commit/0b8068ae20ead69495b5f5739c0d52c651072bcc) strojenie: simdgroup na (token, głowa) zamiast threadgroup z redukcją |
| PR | [#299](https://github.com/trymirai/uzu/pull/299), [#1316](https://github.com/trymirai/uzu/pull/1316) |
| unpolar | **częściowa**: zmiana z #1316 to geometria wątków Metalu; na CPU przenosi się tylko fuzja RMSNorm × waga × SiLU(z), która w llama.cpp połączyłaby trzy przejścia po T × 2048 elementach na warstwę GDN, czyli mały, niezmierzony zysk |

**Problem.** Wyjście rekurencji Gated DeltaNet przechodzi przez RMSNorm po Dv = 128 kanałach każdej głowy, mnożenie przez wagę normy i bramkę `act(z)`, gdzie z to osobny fragment `in_proj`. To operacja elementwise z jedną redukcją na (token, głowa). Przed #1316 kernel uruchamiał na każdą parę (token, głowa) threadgroup 128 wątków, po jednym na kanał, i liczył sumę kwadratów redukcją przez pamięć threadgroup z barierą.

**Mechanizm.**

1. [#299](https://github.com/trymirai/uzu/pull/299): `DeltaNetNormGate` liczy w miejscu `in_out[i] = in_out[i] * inv_rms * norm_weight[i] * act(z[i])` w jednym kernelu, po kernelu rekurencji ([T20](#t20-rekurencja-gated-deltanet-ze-stanem-w-rejestrach-prefill-token-po-tokenie-i-fused-krok-decode) albo [T5](#t5-chunked-prefill-gated-deltanet-w-postaci-wyut-na-jednostkach-macierzowych)). Decode ma tę samą normę i bramkę w kernelu `DeltaNetUpdate`.
2. [#1316](https://github.com/trymirai/uzu/pull/1316): jedna simdgroup (32 lanes) na (token, głowa), 4 kanały na lane wczytywane jako `float4`, suma kwadratów przez `simd_sum`, 4 głowy na threadgroup, bez barier. W HEAD `gdn/norm_gate.metal` ma `HEAD_V_DIM 128`, `HEADS_PER_GROUP 4` i `static_assert` „a simdgroup owns one head”.

Ten sam commit usunął wariant f32 na Metalu (zostało `VARIANTS(T, bfloat)`). Wersja Slang dostała tylko nową sygnaturę siatki, a jej ciało to `// TODO`.

**Efekt.** PR #1316, bez sprzętu i modelu:

- „Kernel: −30 to −41 % (8–16 tokens)”
- „Kernel: −35 % at 512/1,024 tokens”
- „Prefill: ~−0.8 ms per 1k chunk”

**Koszty i ograniczenia.** `HEAD_V_DIM` musi wynosić 128, bo jedna simdgroup obejmuje dokładnie jedną głowę. Modele f32 nie mają już wariantu Metal tego kernela.

**Jak przenieść do innych silników.** Dwie warstwy pomysłu: (a) algorytm, czyli fuzja normy, wagi i bramki w jedno przejście w miejscu, z jedną redukcją na wiersz głowy; (b) Metal: redukcja w obrębie simdgroup (`simd_sum`) zamiast przez pamięć threadgroup, gdy wiersz mieści się w 32 lanes po 4 wartości. Na CPU punkt (b) nie ma odpowiednika, bo wiersz 128 wartości i tak liczy jeden wątek wektorami SIMD.

**Przydatność dla unpolar.** Częściowa. Na iPhonie liczy się tylko (a). W b12110 `build_norm_gated` (`src/models/qwen35.cpp`) to `build_norm` (RMS_NORM i MUL przez wagę, na CPU złączone przez `ggml_compute_forward_rms_norm_mul_fused`), osobny `ggml_silu(z)` i osobny `ggml_mul`: trzy przejścia i dwa tensory pośrednie w każdej z 18 warstw GDN ([raport llama.cpp, T21](ggml-org--llama.cpp.md#t21-operacje-poza-mnożeniem-macierzy-na-cpu-fuzja-rmsnorm-wektorowy-expf-cache-rope-i-fp16)). Port to nowy wzorzec w `ggml_cpu_try_fuse_ops` albo osobny op: na wiersz głowy suma kwadratów, potem `x · inv_rms · w · silu(z)` w jednym przejściu. Interpretacja: przy ubatchu 64 tokenów to 64 × 16 × 128 = 131 072 elementy na warstwę (0,5 MB na tensor F32), mało wobec projekcji, więc zysk będzie mały. Na Macu fuzje Metal llama.cpp obejmują RMS_NORM z MUL, ale nie bramkę ([raport llama.cpp, T53](ggml-org--llama.cpp.md#t53-fuzje-operacji-w-backendzie-metal-ssm_conv-z-silu-gdn-z-kopią-stanu-normy-i-łańcuchy-dodawań)); kernel w stylu uzu używa tylko simdgroup, więc działa na M4. Kroki:

1. Na iPhone Air zmierzyć profilem per op `RMS_NORM` z `MUL`, `SILU` i `MUL` za `GATED_DELTA_NET` w 18 warstwach (karta O08).
2. Jeśli ich udział jest wyraźny: w kopii b12110 (karta O12) dodać fuzję CPU z arytmetyką `rms_norm` i `ggml_v_silu` z b12110, w tej samej kolejności mnożeń. Trzy świeże procesy: ms na element, pik `phys_footprint`, odczyty w granicy 0,01 od stockowego b12110.

### T23. Stan rekurencyjny w drzewie draftów: weryfikacja GDN z maską przodków, StateAdvance i ShortConv

![T23: Stan rekurencyjny w drzewie draftów: weryfikacja GDN z maską przodków, StateAdvance i ShortConv](trymirai--uzu/t23.svg)

| | |
| --- | --- |
| Kategoria | `speculative-decoding` |
| Commity | [`6ba52914d15a`](https://github.com/trymirai/uzu/commit/6ba52914d15aef5c8e408d50789d734189f24bf4) stan ShortConv na węzeł drzewa, [`61e1128b4147`](https://github.com/trymirai/uzu/commit/61e1128b4147293e1e24456d0ba05a9800ebfff7) wprowadzenie: macierz przodków T × T, [`711687d0f001`](https://github.com/trymirai/uzu/commit/711687d0f001c5c546212a47e8a6414b1d35624e) zastąpienie macierzy przedziałami DFS, [`5f01024ba4e5`](https://github.com/trymirai/uzu/commit/5f01024ba4e59ee72759b9e01a195c4e45214bf0) Gram drzewa na MXU i simdgroup, [`35190242cd52`](https://github.com/trymirai/uzu/commit/35190242cd52d8c3ec4f6e6e4be88e4928dc8667) `TreeUpdateSolve`, [`0430f214c1eb`](https://github.com/trymirai/uzu/commit/0430f214c1ebcb42ac4e969d26e13c81681d3cd7) konwolucja wzdłuż ścieżek drzewa, [`15b8e73c83ac`](https://github.com/trymirai/uzu/commit/15b8e73c83aca4c305e297310600c06add786080) `StateAdvance`, [`8377b7657bbd`](https://github.com/trymirai/uzu/commit/8377b7657bbd49fc1d6560e88bcd80e19a5fe7e9) integracja w mikserze, [`43e9fe3dd88d`](https://github.com/trymirai/uzu/commit/43e9fe3dd88deafa9a4e34070efee5d22c62bc53) jeden kernel `TreeVerify`, [`653f7887b47d`](https://github.com/trymirai/uzu/commit/653f7887b47dd5f61cb49e458583bb598692e25e) konwolucja i prep w tym samym dispatchu, limit 16 węzłów, [`068b881f9a5a`](https://github.com/trymirai/uzu/commit/068b881f9a5a9f6484225211caa05ccc59ce11e2) stan konwolucji w `StateAdvance`, [`a672c307479c`](https://github.com/trymirai/uzu/commit/a672c307479c32c73313b0ddafcb91a8a4d9c42d) epilog z RHT i int8 |
| PR | [#160](https://github.com/trymirai/uzu/pull/160), [#554](https://github.com/trymirai/uzu/pull/554), [#557](https://github.com/trymirai/uzu/pull/557), [#569](https://github.com/trymirai/uzu/pull/569), [#576](https://github.com/trymirai/uzu/pull/576), [#605](https://github.com/trymirai/uzu/pull/605), [#606](https://github.com/trymirai/uzu/pull/606), [#609](https://github.com/trymirai/uzu/pull/609), [#996](https://github.com/trymirai/uzu/pull/996), [#1298](https://github.com/trymirai/uzu/pull/1298), [#1387](https://github.com/trymirai/uzu/pull/1387), [#1388](https://github.com/trymirai/uzu/pull/1388) |
| unpolar | **brak**: to część speculative decoding, a unpolar nic nie generuje; nie ma drzewa draftów ani częściowej akceptacji, jest jedna kopia stanu elementu i liniowy prefill pytania |

**Problem.** Weryfikacja drzewa draftów ([T7](#t7-weryfikacja-drzewa-draftów-w-jednym-przebiegu-modelu-docelowego)) maskuje attention, ale warstwa rekurencyjna potrzebuje dla każdego węzła stanu po ścieżce od korzenia. Stan na węzeł to tree_size × głowy × 128 × 128 liczb.

**Mechanizm.**

1. Test przodka przez przedziały DFS: „col is an ancestor-or-self of row iff trie[col].trie_start <= row <= trie[col].trie_end” (#557 dzień po #554 zastąpił nim macierz bajtów T × T).
2. Matematyka chunked ([T5](#t5-chunked-prefill-gated-deltanet-w-postaci-wyut-na-jednostkach-macierzowych)) z maską przodków zamiast przyczynowej: `prefix[i]` to suma log-zaniku po przodkach węzła, `a_mat` i `qkd` liczą Gramy tylko dla par przodek–potomek, `(I + A)⁻¹` przez blokowe podstawianie w przód (w porządku DFS A jest ściśle dolnotrójkątna), a wyjście węzła to `exp(prefix[row])·scale·dot(q[row], h0) + Σ qkd[row, j]·u[j]`: zatwierdzony stan h0 plus wyrazy z drzewa, bez stanu na węzeł.
3. Fuzje: #609 miał osobne dispatche konwolucji, prep, prefiksu, Gramu, solve, wyjścia i norm-gate; #996 jeden `TreeVerify` na (batch, głowa v) z norm-gate; #1298 wciągnął konwolucję i prep, ograniczył drzewo do 16 węzłów i tylko BF16; #1388 epilog zapisuje wejście `out_proj` po RHT jako int8.
4. Akceptacja: `StateAdvance` powtarza regułę delta szeregowo po `accepted_indices` na zatwierdzonym stanie, z k, v, β i log-zaniku z weryfikacji. Stan konwolucji powstaje z 3 ostatnich surowych wejść ścieżki (#1298), od #1387 w tym samym kernelu.
5. ShortConv (LFM2, #160) trzyma stan konwolucji na węzeł `[max_suffix, model_dim, kernel_size-1]`, bo przy jądrze 3–4 to mało pamięci.

**Efekt.**

- PR #569 (M5 Max): „MXU is 1.6x faster Simdgroup on M5 Max on cold buffer (2.2x on hot buffer)”; „for B1 T33–T64, it is basically tied”.
- PR #996: „2x faster gdn verify + less dispatch overheads”, „~2-3% faster e2e decode”.
- PR #1388: „one dispatch fewer per GDN layer, verify −28 µs”.
- PR #1387: „Conv state advanced in StateAdvance: one dispatch fewer per GDN layer.”

**Koszty i ograniczenia.** Kernel fused obsługuje najwyżej 16 węzłów (stąd domyślny budżet drzewa 16), wsparcie 32 węzłów usunięto w #1298. Akceptacja kosztuje O(długość ścieżki × głowy × 128 × 128).

**Jak przenieść do innych silników.** Model hybrydowy ze speculative decoding może liczyć wyjścia węzłów z zatwierdzonego stanu i maski przodków, a przy akceptacji odtworzyć tylko zaakceptowaną ścieżkę zamiast trzymać stan na każdy draft.

**Przydatność dla unpolar.** Brak. unpolar nie generuje tokenów, więc nie ma draftów, drzewa ani częściowej akceptacji. Rozgałęzienie stanu w unpolar to jedna kopia przez `llama_memory_seq_cp` i liniowy prefill pytania. Część wspólna z prefillem, czyli forma chunked z macierzą T, jest oceniona w [T5](#t5-chunked-prefill-gated-deltanet-w-postaci-wyut-na-jednostkach-macierzowych).

### T24. Reużycie KV między zapytaniami: snapshot stałego prefiksu, kolejne tury i prefiks tekstu

![T24: Reużycie KV między zapytaniami: snapshot stałego prefiksu, kolejne tury i prefiks tekstu](trymirai--uzu/t24.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`1315ad8df554`](https://github.com/trymirai/uzu/commit/1315ad8df5549145eb0f5b523216c03607c0b374) wprowadzenie: tryby `ContextMode` None, Static i Dynamic, [`c3d14d1f9905`](https://github.com/trymirai/uzu/commit/c3d14d1f9905e41002883cddc76793f8b3d9004b) zmiana: reużycie po prefiksie tekstu zamiast prefiksu tokenów |
| PR | [#40](https://github.com/trymirai/uzu/pull/40), [#778](https://github.com/trymirai/uzu/pull/778) |
| unpolar | **częściowa**: 37 tokenów szablonu, systemu i nagłówka `State:` jest wspólnych dla wszystkich elementów, ale ich snapshot dla modelu hybrydowego to dodatkowa sekwencja ze stanem rekurencyjnym (ok. 20 MB), więcej niż 11,1 MB marginesu na iPhonie |

**Problem.** Ten sam system prompt albo historia czatu wracają w kolejnych zapytaniach. Bez reużycia każde zapytanie liczy prefill całego tekstu od nowa, choć KV cache jego początku byłby identyczny.

**Mechanizm.**

1. PR #40 (2025-11) dodał do `DecodingConfig` tryb `ContextMode::{None, Static { input }, Dynamic}` (`session/parameter/context_mode.rs`, `session/session.rs`).
   - `None`: stan KV jest kasowany przed każdym uruchomieniem.
   - `Static { input }`: przy pierwszym uruchomieniu silnik robi prefill tekstu `input` bez generowania (`tokens_limit = 0`) i zachowuje wynikowy `Context`, czyli kopię KV cache. Każde kolejne uruchomienie wywołuje `reconfigure_generator`, który resetuje generator i kopiuje zapisane wiersze prefiksu każdej warstwy z powrotem (`copy_slice` po `prefix_segment_length()` wierszach), razem z pozycjami i stanem. Prefill liczy tylko nowy sufiks. `KVCache::clone` alokuje dla kopii tylko `prefix_segment_length() + max_suffix_length` wierszy na warstwę.
   - `Dynamic`: brak resetu między uruchomieniami, więc kolejna tura czatu kontynuuje istniejący KV cache.
2. PR #778 (2026-08) zmienił warunek reużycia w warstwie czatu (`crates/legacy/nagare/src/chat/token.rs`): zamiast „nowe identyfikatory tokenów przedłużają stare” jest „nowy wyrenderowany tekst zaczyna się od starego tekstu”. Ponownie tokenizowany i liczony jest tylko sufiks tekstu. Uzasadnienie z PR: „Previously re-prefilled when text matched but model generated non-canonical tokenization”. Ten sam PR dodał `push_bulk` i `flush_extraction`, bo „extraction output is recomputed from the whole reduction state on every push, which is quadratic over bulk loads”.

Decision models ([T18](#t18-decision-models-klasyfikacja-w-jednym-przebiegu-z-readoutem-tylko-dla-kodów-odpowiedzi)) z tego nie korzystają: każde pytanie jest liczone bezstanowo, razem z całym tekstem `state`.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Tryb `Static` trzyma drugą kopię KV prefiksu i płaci kopię wierszy przy każdym uruchomieniu. Tryb `Dynamic` przenosi stan między niezwiązanymi zapytaniami, jeśli wywołujący go nie skasuje. Reużycie po tekście zostawia w cache tokeny wygenerowane przez model, które mogą się różnić od kanonicznej tokenizacji tego samego tekstu; token na granicy jest tokenizowany od nowa z tekstu.

**Jak przenieść do innych silników.** Najprostsza forma to snapshot stałego prefiksu: prefill raz, kopia stanu, przed każdym zapytaniem przywrócenie kopii zamiast liczenia prefiksu. W modelach hybrydowych kopia obejmuje stan rekurencyjny warstw liniowej attention, którego nie da się przyciąć do krótszego prefiksu, więc snapshot musi być zrobiony dokładnie na granicy prefiksu. Porównywanie po tekście zamiast po tokenach przydaje się tam, gdzie wygenerowana odpowiedź wraca do promptu kolejnej tury.

**Przydatność dla unpolar.** Częściowa. unpolar już reużywa stan w obrębie elementu: stan elementu jest liczony raz, a pytanie startuje z jego kopii (`llama_memory_seq_cp`). Nie reużywa natomiast 37 tokenów szablonu czatu, systemu i nagłówka `State:`, wspólnych dla wszystkich elementów (M24). Interpretacja: przy liniowym koszcie prefillu stanu (256 tokenów w ok. 1 070 do 1 115 ms na iPhone Air) 37 tokenów to ok. 155 do 161 ms na element, ok. 12% z 1 339 ms; nieliniowość przy małych ubatchach może ten zysk zmniejszyć. Snapshot prefiksu w llama.cpp to trzecia sekwencja (`n_seq_max` 3), a w modelu hybrydowym każda sekwencja ma własną komórkę stanu rekurencyjnego. Interpretacja: 40,4 MB stanu rekurencyjnego z ledgera iOS przypada na dwie sekwencje, więc trzecia to ok. 20 MB, czyli więcej niż 11,1 MB marginesu przy `n_ubatch` 64. Zapis stanu poza pamięcią llama.cpp (`llama_state_seq_get_data`) wpada w wykluczenie zapisanego stanu sekwencji na iOS (PERF-08). Na Macu (330,6 MB wobec limitu 730 MB) pamięć nie jest przeszkodą. Kroki:

1. Na Macu w `BasalRuntime`: `n_seq_max` 3, sekwencja prefiksu liczona raz na proces, przed tekstem elementu `llama_memory_seq_cp` z sekwencji prefiksu do sekwencji stanu, potem prefill tylko tekstu elementu.
2. Zmierzyć na MacBooku Air M4 w trzech świeżych procesach ms na element i pik `phys_footprint`; odczyty porównać ze stockowym b12110 (limit 0,01). Interpretacja: wynik powinien być identyczny co do pozycji i stanu, ale granica ubatchy się przesuwa, a zmiana `n_ubatch` z 64 na 128 przesuwa odczyty o 1,781e-03 (M27i), więc różnice rzędu 1e-03 są możliwe.
3. Na iPhonie wrócić do tego dopiero, gdy inna karta zwolni co najmniej ok. 20 MB (np. O07 bez 26,9 MB scratchu Accelerate albo O11 z tańszym stanem rekurencyjnym), i wtedy powtórzyć pomiar z kroku 2 na iPhone Air.

### T25. Kernel kopiowania zaakceptowanych wierszy KV: wariant tylko dla kluczy i odczyty przed zapisami

![T25: Kernel kopiowania zaakceptowanych wierszy KV: wariant tylko dla kluczy i odczyty przed zapisami](trymirai--uzu/t25.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`1ccf18e14eb5`](https://github.com/trymirai/uzu/commit/1ccf18e14eb51b4be88c4ad6cb50d3d6641ea2b0) rozszerzenie: specjalizacja `keys_only`, [`5cf99ee14b40`](https://github.com/trymirai/uzu/commit/5cf99ee14b40c852372448d3301a2c10407e4f7e) strojenie: kafelek dwóch kopii, odczyty przed zapisami i asercja kolejności |
| PR | [#1162](https://github.com/trymirai/uzu/pull/1162), [#1196](https://github.com/trymirai/uzu/pull/1196) |
| unpolar | **brak**: kopie powstają tylko przy akceptacji draftów spekulacji i w warstwach z pierścieniem; unpolar niczego nie generuje, a llama.cpp zapisuje K i V od razu do docelowych komórek |

**Problem.** Po przebiegu modelu wiersze KV sufiksu leżą w obszarze za prefiksem. Gdy zaakceptowana jest tylko część wierszy (ścieżka w drzewie draftów, [T7](#t7-weryfikacja-drzewa-draftów-w-jednym-przebiegu-modelu-docelowego)) albo warstwa trzyma pierścień ([T46](#t46-kv-cache-sliding-window-jako-bufor-pierścieniowy-o-rozmiarze-okna)), trzeba je przenieść na kolejne pozycje kontekstu. Kopia idzie po kodach i skalach w układzie INT8 ([T13](#t13-kv-cache-w-int8-wiersze-obrócone-hadamardem-skale-bf16-na-wiersz-i-kafelki-pod-mma)), więc robi to kernel znający układ.

**Mechanizm.**

1. `KVCacheState::accept` (`mixer/attention/state.rs` w HEAD) tworzy listę `Copy { source, destination }`: źródło to `prefiks + indeks zaakceptowanego wiersza`, cel to kolejna pozycja kontekstu (w pierścieniu modulo pojemność). Kopia powstaje tylko, gdy `source != destination`. Przy warstwie pełnej i akceptacji wszystkich wierszy (prefill, decode bez spekulacji) źródło równa się celowi i kopii nie ma.
2. Kernel `KVCacheUpdate` (`kv_cache_update.metal`) ma jeden wątek na element (głowa KV, kanał), `AXIS(num_kv_heads * head_dim, 256)`, i przechodzi pętlą po liście kopii. Wątek kanału 0 kopiuje też skale wiersza.
3. [#1162](https://github.com/trymirai/uzu/pull/1162): `keys_only SPECIALIZE`; kody i skale V stają się argumentami `OPTIONAL(!keys_only)` i są pomijane (Metal, CPU, sygnatury Slang). Jedyny wywołujący przekazywał `false`. W HEAD `state.rs` nadal przekazuje `false`, a indekser QSA ([T49](#t49-qsa-rzadka-attention-blokowa-z-indekserem-i-top-k-bloków)) ma osobny kernel `IndexerCacheUpdate`.
4. [#1196](https://github.com/trymirai/uzu/pull/1196): kopie w kafelkach `TILE = 2`. Najpierw wszystkie odczyty kafelka (kod K, kod V, skale) do rejestrów, potem wszystkie zapisy („Tiles load before storing”). `encode_accept` sprawdza na CPU, że żadna kopia nie czyta wiersza zapisanego przez wcześniejszą („copy reads a row an earlier copy wrote”), co czyni tę zmianę kolejności legalną.

**Efekt.**

- PR #1196, czas kernela wobec main (hd = head_dim): „M5 Max (MXU layout), hd128 / hd256 | -11 / -17 % | -21 / -24 % | -30 / -33 %”, „M4 (RowMajor), hd128 / hd256 | -15 / -12 % | -46 / -46 % | -58 / -58 %”, „M2 (RowMajor), hd128 / hd256 | -2 / -3 % | -11 / -11 % | -18 / -19 %” dla 1, 16 i 512 kopii.
- PR #1162 nie podaje pomiarów.

**Koszty i ograniczenia.** Zmiana kolejności jest legalna tylko dla kopii monotonicznych, co CPU sprawdza przy każdej akceptacji. Interpretacja: wątek wydaje wszystkie odczyty kafelka (kody K i V, skale, dwie kopie) przed zapisami, zamiast czekać na każdy odczyt przed zapisem, więc zysk rośnie z liczbą kopii (na M4 do „-58 / -58 %” przy 512 kopiach). Wariant `keys_only` nie ma wywołującego w HEAD (sprawdzone `state.rs` i `indexer.rs`).

**Jak przenieść do innych silników.** Kompakcja KV po weryfikacji spekulacji: lista kopii liczona na CPU bez kopii tożsamościowych, sprawdzenie monotoniczności, w kernelu odczyty kilku kopii przed zapisami. W pierścieniu pomijać kopie, których cel nadpisze późniejsza kopia z tej samej partii.

**Przydatność dla unpolar.** Brak. unpolar niczego nie generuje i nie używa spekulacji, a prefill akceptuje wszystkie wiersze, więc w uzu nie powstałaby żadna kopia. llama.cpp b12110 zapisuje K i V przez `ggml_set_rows` od razu pod indeksy komórek ([raport llama.cpp, T36](ggml-org--llama.cpp.md#t36-zapisy-kv-przez-ggml_set_rows-wyrównanie-n_kv-i-stały-kształt-grafu)), bez osobnego kroku kompakcji. Kernel jest tylko na Metal, a `qwen35` nie ma warstw z pierścieniem.

### T26. Polityka split-KV i rozmiaru kafelków attention według zajętości GPU

![T26: Polityka split-KV i rozmiaru kafelków attention według zajętości GPU](trymirai--uzu/t26.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`8af3f886d60e`](https://github.com/trymirai/uzu/commit/8af3f886d60e874f72f4d76627e4dfcb4e632047) wprowadzenie: split-KV z tablicą zmierzonych threadgroup na rdzeń, [`71d7d1889cec`](https://github.com/trymirai/uzu/commit/71d7d1889cecd723adf31aed693c29aca10c82a1) rozszerzenie: podział długiego prefillu, [`72286062d735`](https://github.com/trymirai/uzu/commit/72286062d7356a69e14d9513f44d38c38bb160f6) reguła pierwiastka z limitem 16 podziałów, [`b9f29c3784cc`](https://github.com/trymirai/uzu/commit/b9f29c3784cc4c198f6bc4a02ed22ca42485595a) strojenie: wypełnienie GPU zamiast limitu, [`0d1501438613`](https://github.com/trymirai/uzu/commit/0d1501438613bc9122fa63c702959386c6688756) uproszczenie: reguła dwukrotnego zysku i kafel prefillu 32 wiersze, [`6ab3f5718fb5`](https://github.com/trymirai/uzu/commit/6ab3f5718fb54d7d17da029d0eff115aad5c8d2c) strojenie przed M5: liczone tylko klucze okna |
| PR | [#765](https://github.com/trymirai/uzu/pull/765), [#875](https://github.com/trymirai/uzu/pull/875), [#943](https://github.com/trymirai/uzu/pull/943), [#1193](https://github.com/trymirai/uzu/pull/1193), [#1248](https://github.com/trymirai/uzu/pull/1248), [#1263](https://github.com/trymirai/uzu/pull/1263) |
| unpolar | **brak**: prefill dzieli klucze dopiero od 16 384 zapisanych kluczy, a reszta polityki dotyczy decode; unpolar ma do ok. 1 000 kluczy bez decode, a na iPhonie FA liczą 4 wątki CPU, nie rdzenie GPU do wypełnienia |

**Problem.** Przy kilku wierszach zapytań (decode, krótki sufiks weryfikacji) attention ma mało threadgroup, każdy przechodzi cały KV cache, a większość rdzeni GPU stoi. Split-KV (flash-decoding) dzieli klucze na segmenty liczone równolegle; kernel combine łączy częściowe maksima, sumy i wyjścia. Za dużo podziałów to praca combine i scratch, za mało to puste rdzenie.

**Mechanizm.** W HEAD `backends/metal/kernel/attention/policy.rs`, funkcja `splits()`:

1. Prefill (`q_len > 64`): bez podziału poniżej `PREFILL_SPLIT_MIN_KV = 16384`, wyżej segmenty po ok. 2 048 kluczy, przycięte do 256 MiB wyników częściowych ([#875](https://github.com/trymirai/uzu/pull/875): „Partials capped at 256 MiB: fewer, longer segments when the cap binds; unsplit if < 2 fit”).
2. Decode na MXU (`q_len <= 64`): `round(sqrt(k_len / max(q_len, 16)))`, chyba że podział wypełniający GPU (`gpu_cores * 4 / threadgroups`) jest co najmniej `FILL_SPLITS_MIN_GAIN = 2` razy większy. Wcześniej: tablica `MEASURED_TG_PER_CORE_TENTHS` ([#765](https://github.com/trymirai/uzu/pull/765)), „Split rule sqrt(kv / max(S, 16)), capped at 16 splits for suffixes of 4 or fewer rows” ([#943](https://github.com/trymirai/uzu/pull/943)), limit zastąpiony przez 2 × fill ([#1193](https://github.com/trymirai/uzu/pull/1193)), potem obecna reguła ([#1248](https://github.com/trymirai/uzu/pull/1248): „trade-off between combine work”).
3. Decode przed M5: podziały wypełniające GPU, a dla head_dim ≤ 128 także po kluczach (`SIMD_KEYS_PER_SPLIT = 150`; „Simd decode, measured on M2/M4”). Od [#1263](https://github.com/trymirai/uzu/pull/1263) przy sliding window liczą się tylko klucze okna i sufiksu ([T45](#t45-maska-attention-liczona-w-kernelu-causal-sliding-window-i-maska-przedziałowa)).
4. Kafel: na MXU prefill bierze 32 wiersze (#1248: „prefill tile 32 rows: halve K/V loads while still good occupancy (64 bloat)”), a przed M5 najmniej threadgroup („Every threadgroup reads all of K and V, so fewer threadgroups read less.”).

**Efekt.**

- PR #875 (sprzęt nienazwany): „kernel speedup: 9% @16k, 12.6% @61k, 16.4% @102k”.
- PR #1193 (sprzęt nienazwany), batch 1: „-36 % (1.6×)” hd128 16K, „-68 % (3.1×)” hd128 244K, „-30 % (1.4×)” hd256 16K, „-33 % (1.5×)” hd256 244K; batch 8 i więcej „unchanged”.
- PR #1248: „prefill kernel 6% faster (inkling shapes) and 2-3% (qwen) [M5 max]”.

**Koszty i ograniczenia.** Każdy podział to wiersze wyników częściowych w scratchu i praca combine; limit 256 MiB ogranicza podział przy wielu głowach. Stałe są zmierzone na konkretnych układach, a pomiary #875 i #1193 zaczynają się od 16K kluczy.

**Jak przenieść do innych silników.** Liczbę podziałów brać z pierwiastka z (klucze / wiersze zapytań), a na podział „wypełnij urządzenie” przechodzić tylko przy co najmniej dwukrotnym zysku; prefill dzielić dopiero przy bardzo długim KV i z limitem scratchu. llama.cpp na CPU dzieli KV między wątki dla jednego wiersza zapytania od 512 wierszy KV ([raport llama.cpp, T33](ggml-org--llama.cpp.md#t33-flashattention-jako-op-ggml-i-jego-implementacja-na-cpu-online-softmax-kafelki-i-podział-kv)).

**Przydatność dla unpolar.** Brak. Prefill w uzu dzieli klucze dopiero od 16 384 kluczy, a unpolar ma `n_ctx` 1 024 na iOS i 2 048 na Macu. Pytanie do 64 tokenów (z 38–80) wpada w klasę sufiksu do 64 wierszy, ale na iPhonie FA liczą 4 wątki CPU z pracą rozdzieloną po wierszach i głowach, więc nie ma rdzeni GPU do wypełnienia. Kafel 32 wierszy działa tylko na MXU, więc nie dotyczy M4.

### T27. Wagi kodowane kratowo (trellis, QTIP) z transformacją Kroneckera aktywacji

![T27: Wagi kodowane kratowo (trellis, QTIP) z transformacją Kroneckera aktywacji](trymirai--uzu/t27.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`53ef316c0359`](https://github.com/trymirai/uzu/commit/53ef316c0359c54090bcaf7a2a6dddde62bb801f) wprowadzenie: transformacja aktywacji, [`663d27ffe9c9`](https://github.com/trymirai/uzu/commit/663d27ffe9c97522be93bc80f2ed57c54ba19709) wprowadzenie: GEMM na M5, [`2229bf8521ec`](https://github.com/trymirai/uzu/commit/2229bf8521ecfca6e6f6a6ff73aaa09ed2ea9b6c) strojenie kafelków, [`333c5f2b6125`](https://github.com/trymirai/uzu/commit/333c5f2b61253102dd7a0637a5d95984b93d63c0) strojenie: jedna taśma i jeden dekoder, [`6d06d36a68b3`](https://github.com/trymirai/uzu/commit/6d06d36a68b380719f797a0c26aeb96ef408d1be) GEMM przed M5, [`23ac62825968`](https://github.com/trymirai/uzu/commit/23ac6282596858de3938c2c513ed3df7fe757b3e) kernel decode przed M5, [`1866d189f91a`](https://github.com/trymirai/uzu/commit/1866d189f91a5083dbb1394eeaee07ff8ecdfb6d) strojenie: bez dopełnienia ogona, [`158162140250`](https://github.com/trymirai/uzu/commit/158162140250b1c5258b8616f210fd5afa611ad0) obsługa modelu, [`db3c981d929b`](https://github.com/trymirai/uzu/commit/db3c981d929bd1988a038d6e2ab30eed928c9191) rozszerzenie na tied embeddings, [`1a65b7ceecc8`](https://github.com/trymirai/uzu/commit/1a65b7ceecc840a85c2fe0334ed37ec152fed1c0) referencja CPU i test logitów, [`eaf044ebd8bb`](https://github.com/trymirai/uzu/commit/eaf044ebd8bb9a06c3382790951675d058017522) port na Vulkan, [`11d4db65145d`](https://github.com/trymirai/uzu/commit/11d4db65145dee524134ddf1a32f1678c6d1ceee) rozszerzenie na ekspertów MoE |
| PR | [#884](https://github.com/trymirai/uzu/pull/884), [#888](https://github.com/trymirai/uzu/pull/888), [#998](https://github.com/trymirai/uzu/pull/998), [#1004](https://github.com/trymirai/uzu/pull/1004), [#900](https://github.com/trymirai/uzu/pull/900), [#1071](https://github.com/trymirai/uzu/pull/1071), [#1076](https://github.com/trymirai/uzu/pull/1076), [#899](https://github.com/trymirai/uzu/pull/899), [#1202](https://github.com/trymirai/uzu/pull/1202), [#1292](https://github.com/trymirai/uzu/pull/1292), [#1294](https://github.com/trymirai/uzu/pull/1294), [#1355](https://github.com/trymirai/uzu/pull/1355) |
| unpolar | **brak**: to około 2–3 bitów na wagę, a unpolar dopuszcza tylko Q8_0 (MODEL-04); mniejszy plik nie da marginesu, bo zmapowane wagi to 1,0 MB z 121,8 MB ledgera iOS |

**Problem.** Przy 2–3 bitach na wagę kwantyzacja skalarna daje każdej wadze tylko 4 do 8 poziomów. Kod kratowy (trellis) w stylu QTIP opisuje wiersz wag ciągiem bitów: stan przechodzi przez kolejne wartości, a wartość wagi liczy się ze stanu wzorem zamiast z tablicy.

**Mechanizm.**

1. Wagi: `QtipGaussianSpec { vector_width, transition_bits, restart_columns, codebook: TrellisCodebook { scale, offsets[4] }, layout, tape: 2 }`. Każdy wiersz to taśma bitów. 16-bitowy stan przesuwa się o `transition_bits` bitów na `vector_width` wag, jest haszowany (`hash_without_final_fold`, stałe `0xCFCCB83F`, `0x584B4AA3`, `0x85EBCA6B`), a bajty hasza dają wagi przesunięte o `WEIGHT_BIAS` 54. Wartość: `W = row_scale * (codebook.scale * level + offsets[k % 4])` (`moe_trellis.h`). Formaty V2/V4, T4–T8, restart co R0–R128 kolumn. Interpretacja: bitów na wagę jest T/V, np. V4/T8 to 2 bity.
2. Aktywacje: `TrellisTransform` (`activation_transform/trellis.metal`) mnoży przez znaki, miesza nieparzysty czynnik wymiaru gęstą macierzą `mixing × mixing` w iloczynie Kroneckera z Hadamardem potęgi dwójki (5120 = 5 × 1024), potem kwantyzuje do int8 z jedną skalą na wiersz tokenu i 4 sumami grup kolumn dla poprawki `offsets[k % 4]`.
3. GEMM na M5: int8 aktywacji × int8 poziomów na MXU (jednostki macierzowe GPU w M5 i A19), potem `(level_dot * codebook.scale + dot(column_group_sums, offsets)) * row_scale * activation_scale`.
4. Przed M5: GEMM trzyma zdekodowane poziomy jako half w pamięci threadgroup i liczy simdgroup MMA ([#900](https://github.com/trymirai/uzu/pull/900)); kernel decode dla 1–8 wierszy ([#1071](https://github.com/trymirai/uzu/pull/1071)) zamienia int8 na float sztuczką 0x6400 i liczy FMA: „Lane partials are exact integers in float, so the cross-lane sum is an int simd_sum”.
5. [#1004](https://github.com/trymirai/uzu/pull/1004): „One code tape and one decoder for every trellis format (V2/V4, T4–T8, R0/R40/R48/R64/R128), with no load-time permutation.” Stare pakiety konwertuje offline `tools/convert_trellis_tape.py`.

**Efekt.**

- PR #1004 (M5 Max, „interleaved ABBA, output bit-identical”, kolumna „vs c07”): „Qwen3.8-27B-XS decode | 1.114×”, „Qwen3.5-2B-S decode | 1.117×”, „XS prefill, 4096 tokens | 0.805× time”, „GEMM, 17 formats × M=1/16/32/1024 | 0.53–1.00× time”.
- PR #998: „~5% faster at GEMM kernels”; PR #1076: „~3-8% faster”.
- Żaden commit nie porównuje jakości ani rozmiaru z innymi formatami.

**Koszty i ograniczenia.** Dekodowanie kosztuje haszowanie całkowitoliczbowe na każde 4 wagi. Transformacja Kroneckera potrzebuje całego wiersza w jednej threadgroup, stąd `MAX_DIMENSION = 20480` i Hadamard 512–4096. Jedna skala na wiersz tokenu jest grubsza niż skala na 128 w [T14](#t14-kwantyzacja-aktywacji-do-int8-a8w8-a8w4-i-iloczyny-int8-na-mxu). Zmiana taśmy wymagała ponownej konwersji modeli, a każdy backend (Metal MXU, Metal przed M5, Vulkan, CPU) ma osobne kernele.

**Jak przenieść do innych silników.** Wzór jest wspólny z formatem EXL3 ([raport ExLlamaV3, T1](turboderp-org--exllamav3.md#t1-format-exl3-trellis-na-kafelkach-1616-z-proceduralnym-codebookiem-i-rotacjami-hadamarda)) i typami IQ*_KT z kernelami CPU ([raport ik_llama.cpp, T5](ikawrakow--ik_llama.cpp.md#t5-trellis-quants-iq1_ktiq4_kt-i-gyro-kod-kratowy-z-całkowitoliczbowym-generatorem)): codebook liczony ze stanu zamiast tablicy, rotacja aktywacji przed mnożeniem i iloczyn int8 × int8 z poprawką offsetów przez sumy grup kolumn.

**Przydatność dla unpolar.** Brak. Wagi 2–3-bitowe łamią regułę Q8_0, a zysk nie uzasadnia jej zmiany. Na iOS pik `phys_footprint` liczy z wag tylko 1,0 MB, więc mniejszy plik nie zwalnia marginesu. Interpretacja: prefill elementu na CPU ogranicza mnożenie, nie odczyt wag, a dekodowanie kraty dokłada haszowanie. uzu ma na CPU tylko kernel referencyjny, który dekoduje całą macierz do `Vec<f32>` przy każdym wywołaniu.

### T28. Wagi 2-bitowe w modelach Dash

![T28: Wagi 2-bitowe w modelach Dash](trymirai--uzu/t28.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`69c64cbe2aa9`](https://github.com/trymirai/uzu/commit/69c64cbe2aa931bb8f82f8ad95ca82fa214691d2) wprowadzenie: `U2`, układ MXU-tiled i ścieżka int8, [`3909d5b52124`](https://github.com/trymirai/uzu/commit/3909d5b521243edeccafb771a404706d221bc8a2) GEMV MXU-tiled dla 2 bitów, [`c2afb5b0538f`](https://github.com/trymirai/uzu/commit/c2afb5b0538f63406de0a4df8f56d4817b715260) rozszerzenie na GPU przed M5, [`1b0eff2c95db`](https://github.com/trymirai/uzu/commit/1b0eff2c95db075984ae0f547587e1092774edd4) poprawka rozmiaru grupy, rozdzielenie `block_k` i grupy, [`56d4e35080b4`](https://github.com/trymirai/uzu/commit/56d4e35080b423123be181513f2923db18683a5a) rozszerzenie: Hadamard 128 i 2-bitowy lookup dla kvs-dash, [`bfee0f5323f0`](https://github.com/trymirai/uzu/commit/bfee0f5323f031298fc210cbb6d447e781b8161f) GEMV Vulkan ze skalą i biasem, [`eaf044ebd8bb`](https://github.com/trymirai/uzu/commit/eaf044ebd8bb9a06c3382790951675d058017522) kernele int8 Vulkan |
| PR | [#1054](https://github.com/trymirai/uzu/pull/1054), [#1089](https://github.com/trymirai/uzu/pull/1089), [#1090](https://github.com/trymirai/uzu/pull/1090), [#1137](https://github.com/trymirai/uzu/pull/1137), [#1198](https://github.com/trymirai/uzu/pull/1198), [#1293](https://github.com/trymirai/uzu/pull/1293), [#1294](https://github.com/trymirai/uzu/pull/1294) |
| unpolar | **brak**: wagi 2-bitowe łamią regułę Q8_0 (MODEL-04), ścieżka mnożenia to int8 na MXU i kernele GPU, a żaden commit nie podaje pomiaru szybkości ani jakości |

**Problem.** Modele, które PR nazywają „Dash” (#1054, #1090, „kvs-dash” w #1198), mają wagi po 2 bity. Kod nie opisuje bliżej tej linii modeli. Silnik potrzebował dla nich formatu, układu w pamięci i kerneli dla wszystkich ścieżek mnożenia: GEMM na MXU (jednostki macierzowe GPU w M5 i A19), GEMV dla decode i GPU przed M5.

**Mechanizm.**

1. [#1054](https://github.com/trymirai/uzu/pull/1054) dodał `QuantizationMode::U2`: 4 kody w bajcie, skala symetryczna („symmetric row scale” w tytule; Interpretacja z loadera: na wiersz albo na blok 128 wzdłuż K) albo wariant ScaleBias ze skalą i biasem. Wagi dla MXU są układane w kafelki `MXU_TILED_W2_BLOCK_ROWS = 16` ([T34](#t34-przepakowanie-układu-wag-przy-ładowaniu-kafelki-mxu-i-przeplecione-wiersze)). Kursor kodów w `cursor.h` wyłuskuje 2-bitowe pola przesunięciem i maską, a GEMM na MXU mnoży je jako int8 z aktywacjami int8 ([T14](#t14-kwantyzacja-aktywacji-do-int8-a8w8-a8w4-i-iloczyny-int8-na-mxu)). Maski znaku XOR, którą 4- i 8-bitowe kody zamieniają przy ładowaniu na kody ze znakiem, 2 bity nie mają (`U2 => None`).
2. [#1089](https://github.com/trymirai/uzu/pull/1089): GEMV dla decode czyta te same kafelki MXU.
3. [#1090](https://github.com/trymirai/uzu/pull/1090): na GPU przed M5 rdzeń small-batch ([T30](#t30-mnożenie-dla-małego-m-kafelek-bm8-batched-gemv-i-rdzeń-small-batch-przed-m5)) dostaje aktywacje `ActivationFormat::PackedHalf { block_k, bits }` i ScaleBias z `BLOCK_K` 128.
4. [#1137](https://github.com/trymirai/uzu/pull/1137) naprawił rozmiar grupy U2 i oddzielił kafelek K od grupy skali. W HEAD `gemm.metal` ma `CONSTRAINT((BITS == 2) == (BLOCK_K == 128))`.
5. [#1198](https://github.com/trymirai/uzu/pull/1198): „Add missing kvs-dash support for Hadamard-128, rotated embedding stacks, and 2-bit lookup.” Interpretacja: te modele łączą 2 bity z rotacją Hadamarda w blokach 128 ([T12](#t12-randomized-hadamard-transform-incoherence-processing-z-fuzją-w-normie-embeddingu-i-epilogu-gemm)).
6. Vulkan: [#1293](https://github.com/trymirai/uzu/pull/1293) GEMV ze skalą i biasem, [#1294](https://github.com/trymirai/uzu/pull/1294) kernele int8: „Four 2-bit codes of byte `index` become four int8 values”.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Kafelek K jest dla 2 bitów sztywno równy 128. Na MXU 2 bity działają tylko z aktywacjami int8, a na Vulkanie nie ma GEMM z aktywacjami bf16 dla 2 bitów („with bf16 activations every batch runs on the GEMV”). Każda ścieżka (MXU, przed M5, Vulkan) ma własny wariant. Jakości modeli 2-bitowych repozytorium nie dokumentuje.

**Jak przenieść do innych silników.** Wzór jest prosty: 2-bitowe kody rozwinięte w rejestrach do int8 i mnożone przez int8 aktywacji, ze skalą stosowaną raz na blok 128 albo na wiersz. W ggml odpowiednikami są Q2_K ([raport llama.cpp, T2](ggml-org--llama.cpp.md#t2-k-quants-super-bloki-po-256-wag-z-kwantyzowanymi-skalami-i-mieszanki-typów)) i IQ2_XXS ([raport llama.cpp, T3](ggml-org--llama.cpp.md#t3-i-quants-i-importance-matrix-kraty-e8-nieliniowy-iq4_nl-i-statystyki-aktywacji)).

**Przydatność dla unpolar.** Brak. Wagi 2-bitowe są poniżej Q8_0, czego MODEL-04 zabrania, a uzu nie pokazuje zysku, który uzasadniałby zmianę reguły. Pik `phys_footprint` na iOS liczy z wag tylko 1,0 MB, więc mniejszy plik nie daje marginesu. Ścieżki mnożenia są wyłącznie GPU (Metal i Vulkan); CPU uzu ma tylko kernel referencyjny.

### T29. Konwersja int na float przez mantysę (magic number) w iloczynach kwantyzowanych

![T29: Konwersja int na float przez mantysę (magic number) w iloczynach kwantyzowanych](trymirai--uzu/t29.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`d96d08917ab5`](https://github.com/trymirai/uzu/commit/d96d08917ab5a3d59eeb78f6900865160d984727) wprowadzenie: kody 4-bitowe w `qmv`, [`c7a54997c5b5`](https://github.com/trymirai/uzu/commit/c7a54997c5b5e30cd6555ccba7e2ce35c3ca05be) rozszerzenie na 8 bitów, [`419082cb7000`](https://github.com/trymirai/uzu/commit/419082cb7000c3e84b7373ac91f2e71c73756c7b) zero-pointy AWQ bez rozgałęzień, [`bd3c8983f5f1`](https://github.com/trymirai/uzu/commit/bd3c8983f5f179066cdf2c24ef794ade4bac8f86) nowy GEMV: zero-point w stałej `origin`, [`6c4fa4f04e83`](https://github.com/trymirai/uzu/commit/6c4fa4f04e8361a0ec0bf0414ea68b552f9c57f1) usunięcie pierwszych helperów `uint_to_fp`, [`72286062d735`](https://github.com/trymirai/uzu/commit/72286062d7356a69e14d9513f44d38c38bb160f6) wspólne `float_with_offset` i `round_to_byte`, [`ece61cb866bf`](https://github.com/trymirai/uzu/commit/ece61cb866bf8f94b9112bf894045347976abde8) pary half dla 4 bitów i offset 1,5·2^23 dla 8 bitów, [`23ac62825968`](https://github.com/trymirai/uzu/commit/23ac6282596858de3938c2c513ed3df7fe757b3e) bajty przez half 0x6400, [`c2afb5b0538f`](https://github.com/trymirai/uzu/commit/c2afb5b0538f63406de0a4df8f56d4817b715260) pary half dla 2 bitów |
| PR | [#330](https://github.com/trymirai/uzu/pull/330), [#347](https://github.com/trymirai/uzu/pull/347), [#375](https://github.com/trymirai/uzu/pull/375), [#741](https://github.com/trymirai/uzu/pull/741), [#905](https://github.com/trymirai/uzu/pull/905), [#943](https://github.com/trymirai/uzu/pull/943), [#1023](https://github.com/trymirai/uzu/pull/1023), [#1071](https://github.com/trymirai/uzu/pull/1071), [#1090](https://github.com/trymirai/uzu/pull/1090) |
| unpolar | **brak**: trik omija wolną konwersję int→float na GPU Apple i daje zysk tylko w GEMV dla M = 2–4 (PR #330: „M=1 unchanged”); na CPU iPhone’a iloczyny Q8_0 są całkowitoliczbowe, a NEON ma wektorową instrukcję konwersji |

**Problem.** Kernel GEMV dla wag kwantyzowanych zamienia każdy kod na float przed mnożeniem. Na GPU Apple `air.convert` idzie przez SFU (jednostkę funkcji specjalnych). PR #330: „`air.convert.f.f32.s.i32` (SFU, ~4c) is the latency bottleneck at M≥3”.

**Mechanizm.** Float32 o wykładniku 2^23 ma ostatni bit mantysy wart 1, więc wzorzec bitowy `0x4B000000 | n` to dokładnie 2^23 + n dla 0 ≤ n < 2^23. Jedno OR i jedno odejmowanie zastępują konwersję: „load i16 → and mask → or 0x4B000000 (~1c) → bitcast (free) → fsub (~1c) → fmul → fadd” (PR #330).

1. [#330](https://github.com/trymirai/uzu/pull/330): `uint_to_fp` i `uint4_to_fp4` dla kodów 4-bitowych (bf16 przez `0x4300` i odjęcie 128), po 4 kody i `dot`. PR usunął wcześniejszy trik MLX (aktywacje dzielone przez 16, 256 i 4096) i osobny `qdot_zero_point`: zero-point trafił do biasu `-s * zp`.
2. [#347](https://github.com/trymirai/uzu/pull/347): kody 8-bitowe, cztery z jednego słowa u32. [#375](https://github.com/trymirai/uzu/pull/375): cztery zero-pointy naraz (`uchar4`) i przesunięcia zamiast rozgałęzień.
3. [#741](https://github.com/trymirai/uzu/pull/741): nowy GEMV odejmuje od 2^23 + kod stałą `origin` = 2^23 + zero-point (albo punkt środkowy 8 lub 128), więc jedno odejmowanie usuwa offset i zero-point. W HEAD to `float_with_offset(code) - origin` (`gemv/common/quant_chunk.h`, `quant_metadata.h`), a `float_with_offset` siedzi od [#943](https://github.com/trymirai/uzu/pull/943) w `common/conversion.h`. #905 usunął pierwsze helpery jako nieużywane.
4. Małe batche przed M5 ([T30](#t30-mnożenie-dla-małego-m-kafelek-bm8-batched-gemv-i-rdzeń-small-batch-przed-m5)): `magic_code_float` dodaje `W8_MAGIC_FLOAT_OFFSET = 0x4B400000` (1,5·2^23), więc kod minus 128 może być ujemny, a offset wchodzi w bias `magic_dequant_bias(scale) = -12582912.0f * scale`: jedno `fma` daje scale·(kod − 128). Interpretacja: to dokładne, bo 3·2^22 razy skala bf16 (8 bitów mantysy) mieści się w mantysie f32. `w4_pair` i `w2_pair` wstawiają po dwa kody w mantysy pary half.
5. [#1071](https://github.com/trymirai/uzu/pull/1071): `bytes_to_float` z komentarzem „A byte ored with 0x6400 is the half 1024 plus the byte, so the subtraction is exact.”; int8 ze znakiem najpierw XOR `0x80808080`.
6. Kierunek odwrotny, float → bajt: `round_to_byte(x)` = młodszy bajt wzorca `x + 0x1.8p23f`, z zaokrągleniem do parzystej ([T13](#t13-kv-cache-w-int8-wiersze-obrócone-hadamardem-skale-bf16-na-wiersz-i-kafelki-pod-mma)).

Loader prefillu GEMM (`dequantize` w `quant_unpack.h`) w HEAD konwertuje zwykłym rzutowaniem `ComputeT(code)`, a ścieżka int8 na MXU ([T14](#t14-kwantyzacja-aktywacji-do-int8-a8w8-a8w4-i-iloczyny-int8-na-mxu)) niczego nie konwertuje.

**Efekt.**

- PR #330 (kształty „Llama-3-8B shapes”, sprzęt niepodany), przyspieszenie dla M=2 / M=3 / M=4: „MLX BF16 gs128 | ~noise | 5–12% | 4–9%”, „ZP F16 gs64 | 1–12% | 12–14% | 12–15%”; „M=1 unchanged (bandwidth-bound)”; „80% fewer `air.convert` ops in AIR”; „occupancy stays ~26% because Shader Launch hardware saturates at 54%”.
- #347, #375 i późniejsze commity nie podają pomiarów.

**Koszty i ograniczenia.** Kod musi mieścić się w mantysie: n < 2^23 dla float, n < 2^10 dla half, n < 2^7 dla bf16 (dlatego bf16 tylko dla 4 bitów). Kody ze znakiem trzeba najpierw przesunąć do zakresu bez znaku. Zysk jest tylko tam, gdzie kernel przestaje być ograniczony pamięcią: przy M=1 PR nie widzi różnicy.

**Jak przenieść do innych silników.** Dotyczy kerneli GPU, w których konwersja int→float idzie przez wolniejszą jednostkę niż OR i FADD. Stałą przesunięcia warto połączyć z zero-pointem albo biasem dekwantyzacji, żeby zostało jedno odejmowanie albo jedno `fma`.

**Przydatność dla unpolar.** Brak. Na iPhonie ścieżka CPU ggml mnoży Q8_0 × Q8_0 na int8 i nie konwertuje wag na float, a backend BLAS dekwantyzuje Q8_0 do F32 kodem NEON. Interpretacja: na CPU ARM konwersja to zwykła instrukcja wektorowa (`scvtf`), bez wąskiego gardła SFU z PR #330. Na Macu llama.cpp liczy prefill Q8_0 w `kernel_mul_mm_q8_0_f32` ([raport llama.cpp, T51](ggml-org--llama.cpp.md#t51-mnożenia-macierzy-na-metalu-simdgroup-mul_mm-few-row-mma-mat-vec-i-kernele-q8_0)), a uzu nie stosuje triku w swoim loaderze prefillu i mierzy zysk tylko dla M = 2–4 w GEMV, czyli w decode.

### T30. Mnożenie dla małego M: kafelek BM=8, batched GEMV i rdzeń small-batch przed M5

![T30: Mnożenie dla małego M: kafelek BM=8, batched GEMV i rdzeń small-batch przed M5](trymirai--uzu/t30.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`6ba52914d15a`](https://github.com/trymirai/uzu/commit/6ba52914d15aef5c8e408d50789d734189f24bf4) wprowadzenie: batched GEMV do 8 wierszy, [`df26ead54a84`](https://github.com/trymirai/uzu/commit/df26ead54a8484f6f30ea8953c55d9d4e5c59d3e) kafelek BM=8 w QMM, [`419082cb7000`](https://github.com/trymirai/uzu/commit/419082cb7000c3e84b7373ac91f2e71c73756c7b) strojenie: próg z 8 na 5, [`ae053c440cbd`](https://github.com/trymirai/uzu/commit/ae053c440cbdae8e21d7abf79a1beee544a0176c) kwantyzowany GEMV do progu batcha, [`968a25e245ee`](https://github.com/trymirai/uzu/commit/968a25e245ee05ad9fe769c1342f28e4c004cd87) kafelek 32-wierszowy dla M niepodzielnego przez 8, [`040adf2fa9ed`](https://github.com/trymirai/uzu/commit/040adf2fa9eda4194e5ed0a0cb591b58479b8c23) 16-wierszowy kafelek int8 na MXU, [`bd374af56722`](https://github.com/trymirai/uzu/commit/bd374af567221e281538de47987ce35429f91376) trasy QMV dla warstw Weavera, [`ece61cb866bf`](https://github.com/trymirai/uzu/commit/ece61cb866bf8f94b9112bf894045347976abde8) rdzeń register-MMA dla M 4–8 przed M5 i pakowane aktywacje half, [`c2afb5b0538f`](https://github.com/trymirai/uzu/commit/c2afb5b0538f63406de0a4df8f56d4817b715260) rozszerzenie na wagi 2-bit, [`d2068a7c36fe`](https://github.com/trymirai/uzu/commit/d2068a7c36fe8671ddfb379dce7b20ef3a0a98ca) rozszerzenie na W4 symetryczne, [`41d61a091af1`](https://github.com/trymirai/uzu/commit/41d61a091af1180c5a282cd95008814929044b39) routing małych batchy do GEMM int8 na MXU |
| PR | [#160](https://github.com/trymirai/uzu/pull/160), [#340](https://github.com/trymirai/uzu/pull/340), [#375](https://github.com/trymirai/uzu/pull/375), [#696](https://github.com/trymirai/uzu/pull/696), [#742](https://github.com/trymirai/uzu/pull/742), [#764](https://github.com/trymirai/uzu/pull/764), [#927](https://github.com/trymirai/uzu/pull/927), [#1023](https://github.com/trymirai/uzu/pull/1023), [#1090](https://github.com/trymirai/uzu/pull/1090), [#1219](https://github.com/trymirai/uzu/pull/1219), [#1312](https://github.com/trymirai/uzu/pull/1312) |
| unpolar | **brak**: M od 2 do 16 to weryfikacja speculative decoding; u unpolar tyle wierszy mają tylko rzadkie ogony po podziale na ubatche, na Macu llama.cpp b12110 liczy je już few-row MMA dla Q8_0, a iOS liczy na CPU |

**Problem.** Między decode (M = 1, GEMV) a prefillem (M rzędu setek) leży weryfikacja speculative decoding: od 2 do kilkudziesięciu wierszy. PR #340: „QmvFast reloads weights from memory once per output row — at small M (batch_dim) the kernel is bandwidth-bound and M identical weight reads dominate runtime.” Duży kafelek GEMM przy małym M liczy z kolei głównie dopełnienie: „BM=32 running on M=8 wastes 75% of the threads”.

**Mechanizm.**

1. Batched GEMV ([#160](https://github.com/trymirai/uzu/pull/160)): dispatch przyjmuje M ≤ `UZU_GEMV_MAX_BATCH` (domyślnie 8), a wariant `gemv_bp` liczy w threadgroup 2 albo 4 wiersze, więc macierz wag jest czytana raz dla kilku wierszy. [#696](https://github.com/trymirai/uzu/pull/696) dopuszcza do tego progu także kwantyzowany GEMV.
2. Kafelek BM=8 ([#340](https://github.com/trymirai/uzu/pull/340)): `QmmTransposed` dostaje kafelek BM=8, BK=32, BN=32 z jedną simdgroup dla M w [8, 48); [#375](https://github.com/trymirai/uzu/pull/375) obniża dolny próg do 5. „Metal's simdgroup matmul works on 8×8 blocks, so BM=8 is the smallest tile that fills one block exactly.”
3. M niepodzielne przez 8 ([#742](https://github.com/trymirai/uzu/pull/742), M1/M2): kafelek 32-wierszowy zamiast 8-wierszowego, bo „m=8 → 1, m=9 → 2 which is doubling”, a „Every one of those threadgroups reads the same weights”. W HEAD `simdgroup_quant_tile` daje 8×32×32 dla M ≤ 16, a powyżej reguły z [T31](#t31-gemm-prefillu-przed-m5-dekwantyzacja-w-f32-lub-half-większy-kafelek-i-wyrównana-kopia-a).
4. Rdzeń register-MMA przed M5 ([#1023](https://github.com/trymirai/uzu/pull/1023)): `small_batch_mma_core.h` z kafelkami `Tile8x32x64_Simdgroups1x2x4` i `Tile8x32x128_Simdgroups1x2x4` (2 simdgroup wzdłuż N, 4 wzdłuż K). Wagi nie przechodzą przez pamięć threadgroup; tam trafiają tylko sumy częściowe K. Aktywacje przychodzą jako `PackedHalf` (`PackedHalfLayout`: wartości w kolejności kroków MMA 8×8 i par wierszy plus sumy grup na wiersz), zapisywane wprost przez kernele `activation_transform.metal` i `gated_act_mul.metal`. [#1090](https://github.com/trymirai/uzu/pull/1090) i [#1219](https://github.com/trymirai/uzu/pull/1219) dodają wagi 2-bit i W4 symetryczne (z przeplecionymi wierszami, [T34](#t34-przepakowanie-układu-wag-przy-ładowaniu-kafelki-mxu-i-przeplecione-wiersze)).
5. MXU: [#764](https://github.com/trymirai/uzu/pull/764) daje aktywacjom int8 przy M ≤ 16 kafelek `Tile16x32x256` ([T14](#t14-kwantyzacja-aktywacji-do-int8-a8w8-a8w4-i-iloczyny-int8-na-mxu)); [#1312](https://github.com/trymirai/uzu/pull/1312) kieruje część kształtów, które poszłyby do GEMV, do GEMM int8 (np. wagi 4-bit przy batchu 3–4).

W HEAD `choose_dispatch` (`matmul_metal_kernel.rs`) dla wejść bf16 i wag z `small_m_weights` (W4 g32/64, W8 symetryczne g32/64, W2 g128) wybiera: przed M5 przy M 2–8 i (M ≥ 4 albo W2) rdzeń small-batch, w pozostałych przypadkach batched GEMV (przed M5 M 2–8, z MXU M 2–4). Komentarz: „Small M, one rule for every chip: batched GEMV for M=2..3 (M=2..4 with MXU), the register GEMM above that.”

**Efekt.**

- PR #340 (Apple M4 Pro, BF16, 4-bit MLX, gs=128, przyspieszenie wobec poprzedniego dispatchu): „**8** | **1.67×**”, „**16** | **2.02×**”, „**24** | **2.11×**”, „**40** | **1.13×**”; M=6 „1.01×”, M ≥ 48 „1.00×”; „Biggest wins at wide-N shapes (N=14336, K≥4096)”.
- PR #742 (przed → po): m1 „K14336 N14336 | 9 | 47.77 ms | 25.66 ms”, ale „K2048 N2048 | 15 | 1.40 ms | 1.55 ms”; m2 „K4096 N2048 | 9 | 1.56 ms | 1.80 ms”.
- PR #764: „5% faster kernel wised, 2.5% e2e” (sprzęt i model niepodane). PR #927: „~8us reduced per specdec” (komentarz trasy wymienia M5 Max).
- #160, #375, #696, #1023, #1090, #1219 i #1312 nie podają pomiarów.

**Koszty i ograniczenia.** Kernele produkujące aktywacje muszą znać układ konsumenta, więc normy, RHT i bramki są powiązane z GEMM. Rdzeń small-batch działa tylko dla wejścia i wyjścia bf16 i wybranych kombinacji bitów i grup. Progi są mierzone per układ i były kilka razy poprawiane: #742 ma regresje przy K2048 N2048, a #1314 cofał nadmierny split-K przy batchu 2 ([T33](#t33-split-k-gemm-z-osobnym-kernelem-redukcji-i-podziałem-k-w-threadgroup)).

**Jak przenieść do innych silników.** Wybierać kernel według liczby wierszy: GEMV z kilkoma wierszami na jeden odczyt wag dla 2–4 wierszy, kafelek MMA o wysokości bloku sprzętowego (8) do około 16 wierszy, większe kafelki dalej. Aktywacje warto pakować w kernelu, który je produkuje, od razu w układ rejestrów konsumenta.

**Przydatność dla unpolar.** Brak. Pytanie ma 38–80 tokenów, a element do około 960, więc 2–16 wierszy zdarza się tylko w ogonie po podziale na ubatche. Na Macu (`n_ubatch` 512) taki ogon liczy już few-row MMA z llama.cpp b12110 dla 2–16 wierszy Q8_0, który dekwantyzuje każdą wagę raz dla wszystkich wierszy ([raport llama.cpp, T51](ggml-org--llama.cpp.md#t51-mnożenia-macierzy-na-metalu-simdgroup-mul_mm-few-row-mma-mat-vec-i-kernele-q8_0)). Na iPhonie ogony po podziale na ubatche 64 liczy CPU, gdzie kernele GPU uzu nie mają zastosowania.

### T31. GEMM prefillu przed M5: dekwantyzacja w f32 lub half, większy kafelek i wyrównana kopia A

![T31: GEMM prefillu przed M5: dekwantyzacja w f32 lub half, większy kafelek i wyrównana kopia A](trymirai--uzu/t31.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`41b2e5434eb2`](https://github.com/trymirai/uzu/commit/41b2e5434eb207ad848f0ad48a109d523fcf271d) rozpakowanie 4-bit maskami i skalą/16 zamiast przesunięć, [`5e16f9030351`](https://github.com/trymirai/uzu/commit/5e16f90303519c22c5ffa8354860aee92d3f2693) operandy half/bf16 z akumulatorem float w rdzeniu simdgroup, [`968a25e245ee`](https://github.com/trymirai/uzu/commit/968a25e245ee05ad9fe769c1342f28e4c004cd87) kafelek 32-wierszowy na M1/M2 dla M niepodzielnego przez 8, [`ea52b58792fe`](https://github.com/trymirai/uzu/commit/ea52b58792fe406ddf5af7f93ab64a98f42b88be) wprowadzenie: dekwantyzacja w f32 i zapis jako half, kafelek tylko według M, [`e7e7523cce14`](https://github.com/trymirai/uzu/commit/e7e7523cce144a79bbc7fcc948e31a65aebc4283) strojenie: dekwantyzacja w half, odczyt 4-bit słowami, wektorowa kopia A |
| PR | [#481](https://github.com/trymirai/uzu/pull/481), [#599](https://github.com/trymirai/uzu/pull/599), [#742](https://github.com/trymirai/uzu/pull/742), [#1061](https://github.com/trymirai/uzu/pull/1061), [#1068](https://github.com/trymirai/uzu/pull/1068) |
| unpolar | **częściowa**: działa tylko na Macu M4 przez backend Metal; `kernel_mul_mm_q8_0_f32` w b12110 już trzyma wagi jako half, a do sprawdzenia zostaje kafelek 64 tokenów zamiast 32, bez pomiaru dla Q8_0 |

**Problem.** Na M1–M4 prefill liczy rdzeń `simdgroup_matrix` 8×8 na wagach zdekwantyzowanych do pamięci threadgroup. Commit #1061: „Dequantize in f32 and stage weights as half on M1–M4, where bf16 is emulated.” Wcześniej dekwantyzacja liczyła w bf16, a wybór kafelka zależał od szerokości macierzy i rodziny GPU, więc prefill często dostawał mniejszy kafelek i każdą zdekwantyzowaną wagę używało mniej tokenów.

**Mechanizm.**

1. [#1061](https://github.com/trymirai/uzu/pull/1061): jedna funkcja `dequantize` liczy `fma(code, scale, bias)` w f32, zaokrągla raz do half i zapisuje pary wartości do pamięci threadgroup (`StageT`); kody 4-bit idą po dwa z bajtu, kody 8-bit parami, a kody ze znakiem wracają do postaci bez znaku przez XOR (`0x88` albo `0x80`). Stara wersja w bf16 została usunięta. Kafelek zależy tylko od M (`simdgroup_quant_tile` w `gemm/policy.rs`): M ≤ 16 → `Tile8x32x32_Simdgroups1x1` ([T30](#t30-mnożenie-dla-małego-m-kafelek-bm8-batched-gemv-i-rdzeń-small-batch-przed-m5)); gdy ostatni 64-wierszowy blok byłby wypełniony najwyżej w połowie (M mod 64 w 1..32) → `Tile32x32x32_Simdgroups2x2`; w pozostałych przypadkach `Tile64x64x32_Simdgroups2x2`. Kontrole szerokości i rodziny GPU oraz dwa nieużywane kafelki zniknęły.
2. [#1068](https://github.com/trymirai/uzu/pull/1068): typ obliczeń dekwantyzacji jest oddzielony od typu zapisu: `RightComputeType = half` w `simdgroup_mma_core.h`, `float` w `mxu_mma_core.h`. Kody 4-bit są czytane słowami 32-bitowymi, gdy N % 8 == 0, a kafelek A jest kopiowany wektorami, gdy adres jest wyrównany (`A_VECTOR_COPY_ALIGNMENT`, do 16 bajtów).
3. Poprzednicy: [#481](https://github.com/trymirai/uzu/pull/481) przepisał rozpakowanie 4-bit na `bfloat4(as_type<uchar4>(packed & 0x0f0f0f0fu)) * scale + bias` („reducing AIR from roughly 30 to 12”); [#599](https://github.com/trymirai/uzu/pull/599) dał rdzeniowi simdgroup operandy bf16/half z akumulatorem float ([T1](#t1-jeden-kernel-gemm-prolog-wag-rdzeń-mma-i-transformacja-wyjścia)); [#742](https://github.com/trymirai/uzu/pull/742) wprowadził kafelek 32-wierszowy dla M niepodzielnego przez 8 na M1/M2.

W HEAD rdzeń simdgroup ma `RightStageType = half` dla wag kwantyzowanych i `RightComputeType = half`; rdzeń MXU zapisuje wagi w ich typie i liczy w float ([T2](#t2-gemm-na-jednostkach-macierzowych-m5-mxu-przez-metal-performance-primitives)).

**Efekt.**

- PR #1061 bez liczb: „Weights are unpacked with fast float math and rounded once to half, which M1/M2 run natively, instead of using slow emulated bf16 math.”; „The bigger 64×64 tile is now used for almost all prefill, so each unpacked weight is reused twice as many times.”
- PR #1068: „Batch-1024 GEMM: M3/M4 -2 to -3 %, M1/M2 ~0.” (bez nazwy modelu i formatu wag).

**Koszty i ograniczenia.** Zapis w half traci zakres bf16. Interpretacja z notatek: to bezpieczne, bo skala · kod + bias wag kwantyzowanych mieści się w zakresie half; żaden commit tego nie mierzy. Zmiany z #1068 dają zysk tylko na M3/M4 („M1/M2 ~0”). Ostatni blok kafelka 64×64 może mieć do 63 pustych wierszy, stąd reguła z węższym kafelkiem dla prawie pustego ostatniego bloku. Odczyt słowami 32-bitowymi wymaga N % 8 == 0.

**Jak przenieść do innych silników.** Na GPU bez szybkiego bf16 dekwantyzować w f32 albo half i trzymać kafelek wag w half. Kafelek wybierać tylko według liczby tokenów, z węższą wersją, gdy ostatni blok byłby w większości dopełnieniem. Kopię aktywacji robić wektorowo, gdy adresy są wyrównane.

**Przydatność dla unpolar.** Częściowa. Dotyczy tylko builda na Macu (MacBook Air M4, GPU sprzed M5); iPhone liczy na CPU. W b12110 prefill Q8_0 na Macu idzie przez `kernel_mul_mm_q8_0_f32`: wagi w pamięci threadgroup jako half, aktywacje F32 zamieniane na half, akumulatory float, kafelek 64 wierszy wag × 32 tokeny, krok K 32 ([raport llama.cpp, T51](ggml-org--llama.cpp.md#t51-mnożenia-macierzy-na-metalu-simdgroup-mul_mm-few-row-mma-mat-vec-i-kernele-q8_0)). Zapis w half już tam jest. Różni się kafelek: uzu w prefillu bierze 64 tokeny, więc każda zdekwantyzowana waga obsługuje dwa razy więcej tokenów. Interpretacja: według reguły uzu pytanie z 40 tokenami dostałoby kafelek 64×64, z 70 tokenami 32×32, a element z 960 tokenami 64×64. Kolejność sumowania po K się nie zmienia, więc odczyty powinny zostać identyczne; zysk dla Q8_0 i modelu 0,8B nie jest zmierzony. Na CPU odpowiednikiem byłaby dekwantyzacja kafelka zamiast całej macierzy (26,9 MB „Accelerate scratch”), ale ten kierunek prowadzi już karta O07 przez iloczyny int8, a nie przez kod uzu. Kroki:

1. Na MacBooku Air M4 nagrać ślad GPU jednego elementu i jednego pytania (jak w kroku 2 przy T51 raportu llama.cpp) i policzyć udział `kernel_mul_mm_q8_0_f32` w czasie elementu. Dalej iść tylko wtedy, gdy przekracza 30% (próg roboczy).
2. W kopii b12110 (karta O12) dodać wariant `kernel_mul_mm` dla Q8_0 z 64 tokenami na threadgroup i regułą uzu: węższy kafelek, gdy ostatni blok 64 tokenów byłby wypełniony najwyżej w połowie.
3. Zmierzyć na Macu trzy świeże procesy na tych samych elementach: p95 ms na element, pik `phys_footprint` (limit 730 MB) i odczyty w granicy 0,01 od niezmienionego buildu b12110 na Macu.

### T32. Rozmiar kroku prefillu i domyślna długość kontekstu

![T32: Rozmiar kroku prefillu i domyślna długość kontekstu](trymirai--uzu/t32.svg)

| | |
| --- | --- |
| Kategoria | `batching-scheduling` |
| Commity | [`43fb2e91a2c7`](https://github.com/trymirai/uzu/commit/43fb2e91a2c72794fc9d1b91ca921824435c1035) wprowadzenie domyślnych wartości zależnych od platformy, [`1ffb17e9f9bc`](https://github.com/trymirai/uzu/commit/1ffb17e9f9bc18e3fd652ee4b81a649a510a7f99) strojenie: górny limit kroku z 2048 do 4096 |
| PR | [#33](https://github.com/trymirai/uzu/pull/33), brak numeru PR dla `1ffb17e9f9bc` |
| unpolar | **częściowa**: to odpowiednik `n_ubatch` i `n_ctx`, które unpolar już stroi i mierzy (M27i: `n_ubatch` 128 kosztuje 8,75 MB piku więcej), a uzu nie podaje pomiarów, więc nie dokłada danych |

**Problem.** Prefill długiego promptu dzieli się na kroki. Większy krok to mniej przebiegów i lepsze wykorzystanie mnożeń macierzy, ale też większy bufor aktywacji i większa pojemność sufiksu w każdym KV cache. Długość kontekstu ustala z góry rozmiar KV cache.

**Mechanizm.**

1. PR #33 (2025-09-26) wprowadził rozwiązywalne wartości domyślne (`session/parameter/{prefill_step_size.rs,context_length.rs}`):
   - `PrefillStepSize::{Default, Maximal, Custom}`: `Default` = 64 tokeny na iOS i 256 na pozostałych platformach; `Maximal` = minimum z kontekstu modelu, najmniejszego okna sliding window i 1024.
   - `ContextLength::Default` = 8192 na iOS i 16384 gdzie indziej (z limitem modelu); od tej wartości zależy prealokowany KV cache.
   - Ten sam PR dodał `memory_checker`, który porównuje rozmiar katalogu modelu z 60% RAM.
2. `1ffb17e9f9bc` (2026-01-21) podniósł limit `Maximal` (`default_limit`) z 2048 do 4096. W tym commicie `Default` wynosi już 512 na iOS i 2048 gdzie indziej, z nadpisaniem przez zmienną środowiskową (`env_prefill_step_size_default_override`); same domyślne wartości zmieniły się w commitach spoza tej grupy.
3. W HEAD (nowy silnik, `engine/language_model/stream/stream.rs::prefill`) krok to `ATTENTION_SUFFIX_CAPACITY` = 4096 (`mixer/attention/state.rs`). Prompt jest dzielony przez `tokens.rchunks(max_batch)`, więc niepełny jest pierwszy kawałek, a nie ostatni. Przy warstwach n-gram embeddings ([T55](#t55-n-gram-embeddings-z-tabeli-na-dysku-deduplikacja-odczytów-ominięcie-page-cache-i-overlap-z-gpu)) działa `plan_ngram_prefill_chunks`, który zaczyna od małych kawałków i je powiększa.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Krok jest ograniczony najmniejszym oknem sliding window. Mniejsze wartości domyślne na iOS oszczędzają pamięć kosztem liczby przebiegów. Interpretacja: podział od końca (`rchunks`) sprawia, że ostatni kawałek, z którego czyta się logity, jest zawsze pełny, a niepełny kawałek trafia na początek promptu.

**Jak przenieść do innych silników.** Wartości domyślne zależne od platformy (mniejszy krok i kontekst na telefonie) to tani sposób na zmieszczenie się w limicie pamięci bez osobnej konfiguracji przez użytkownika. Limit kroku warto wiązać z najmniejszym oknem sliding window modelu.

**Przydatność dla unpolar.** Częściowa. `prefill_step_size` w uzu odpowiada `n_ubatch` w llama.cpp, a domyślny kontekst odpowiada `n_ctx`. unpolar ma te parametry ustawione i zmierzone: na iPhone Air pik to 118,93 MB przy `n_ubatch` 64 i 127,68 MB przy 128; większy ubatch jest o 13% szybszy przy dziesięciu pytaniach i o 5,4% przy jednym pytaniu, które zadaje iOS (M27i). uzu przeszedł na iOS z 64 na 512 tokenów, ale na GPU i bez pomiarów, więc nie przenosi się z tego żadna liczba. Do sprawdzenia zostaje tylko kolejność kawałków. Interpretacja: przy 957 tokenach i `n_ubatch` 128 llama.cpp liczy siedem pełnych ubatchy i ostatni z 61 tokenami; podział jak w uzu, z niepełnym kawałkiem na początku, zmienia tylko granice ubatchy, nie ich liczbę, więc zysk byłby najwyżej mały. Kroki (karta O10):

1. Zostawić `n_ubatch` jako dźwignię karty O10: zwiększać go dopiero, gdy inna karta zwolni pamięć.
2. Jeśli karta O10 będzie testować podział promptu, zmierzyć na iPhone Air w trzech świeżych procesach ms na element i pik `phys_footprint` dla podziału od początku i od końca, przy tym samym `n_ubatch`; odczyty porównać ze stockowym b12110 (limit 0,01), bo inne granice ubatchy przesuwają odczyty (64 kontra 128: 1,781e-03, M27i).

### T33. Split-K GEMM z osobnym kernelem redukcji i podziałem K w threadgroup

![T33: Split-K GEMM z osobnym kernelem redukcji i podziałem K w threadgroup](trymirai--uzu/t33.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`9e6fe067b2dd`](https://github.com/trymirai/uzu/commit/9e6fe067b2dd34a50141260dbe5cc3109235ce91) pierwsza wersja: bf16, jeden kafelek, [`77cec2664b2a`](https://github.com/trymirai/uzu/commit/77cec2664b2a884a670d87a2bd5251e66761523d) usunięcie, [`41b2e5434eb2`](https://github.com/trymirai/uzu/commit/41b2e5434eb207ad848f0ad48a109d523fcf271d) ponowne wprowadzenie: partycje K w osi z i kernel redukcji, [`040adf2fa9ed`](https://github.com/trymirai/uzu/commit/040adf2fa9eda4194e5ed0a0cb591b58479b8c23) strojenie: wyższy cel kafelków dla int8 16×32, [`ce6298cb7be8`](https://github.com/trymirai/uzu/commit/ce6298cb7be85667add47eb9dd198473f4528b91) rozszerzenie: cztery simdgroup dzielą K w jednej threadgroup, [`6141a641bdeb`](https://github.com/trymirai/uzu/commit/6141a641bdeb8b628974bcb5bcc3326666ae3834) wektorowa redukcja plasterków K, [`8c591f0a24bf`](https://github.com/trymirai/uzu/commit/8c591f0a24bf4993f1f13a716aa101688c92a5a8) poprawka: bez split-K, gdy kafelki zapełniają rdzenie, [`112c12356a82`](https://github.com/trymirai/uzu/commit/112c12356a82cc5ec6c3b5075f87f979ae0f59cd) wagi 2-bit bez split-K |
| PR | [#253](https://github.com/trymirai/uzu/pull/253), [#258](https://github.com/trymirai/uzu/pull/258), [#481](https://github.com/trymirai/uzu/pull/481), [#764](https://github.com/trymirai/uzu/pull/764), [#893](https://github.com/trymirai/uzu/pull/893), [#1036](https://github.com/trymirai/uzu/pull/1036), [#1314](https://github.com/trymirai/uzu/pull/1314), [#1359](https://github.com/trymirai/uzu/pull/1359) |
| unpolar | **częściowa**: tylko Mac; `kernel_mul_mm` w llama.cpp b12110 nie dzieli K, a pytanie 38–80 tokenów daje mało threadgroup, ale nikt nie zmierzył, czy GPU M4 jest wtedy niedociążone |

**Problem.** GEMM daje jedną threadgroup na kafelek wyjścia M × N, a każda threadgroup przechodzi całe K. Przy małym M (weryfikacja draftów, krótkie prompty) kafelków jest mniej niż miejsc na rdzeniach GPU. PR #481: „SplitK fixes gpu underutilization on small matrices by splitting k dimension loop of traditional gemm into parts which are fed into parallel threadgroups which compute partial results. A separate reduction kernel is used after that.”

**Mechanizm.**

1. [#253](https://github.com/trymirai/uzu/pull/253): pierwszy split-K we wspólnym dispatchu, tylko bf16 i batch 1, gdy `(M/16)·(N/16) ≤ 32 && K/16 ≥ 8`, z 2, 4, 8 albo 16 częściami i jednym kafelkiem 16×32×16. [#258](https://github.com/trymirai/uzu/pull/258) usunął go po trzech dniach bez uzasadnienia (pusty opis PR).
2. [#481](https://github.com/trymirai/uzu/pull/481): `gemm.metal` traktuje `threadgroup_position.z` jako numer części K i zapisuje M·N sum częściowych na część do bufora scratch. `gemm_split_k_reduce.metal` (256 wątków, `float4` po częściach) sumuje je i stosuje transformacje wyjścia. `select_split_k`: `split_k = max(1, 512 / base_tiles)`, ograniczone przez K / align i zmniejszane, aż K dzieli się bez reszty; wymaga M·N % 4 == 0.
3. Podział K w threadgroup ([#893](https://github.com/trymirai/uzu/pull/893)): `Tile16x32x256_Simdgroups1x1x4`, w którym cztery simdgroup jednej threadgroup liczą różne plasterki K tego samego kafelka 16×32, a sumy częściowe są redukowane w pamięci threadgroup. Służy GEMM int8 na MXU przy małym M ([T14](#t14-kwantyzacja-aktywacji-do-int8-a8w8-a8w4-i-iloczyny-int8-na-mxu)); [#1036](https://github.com/trymirai/uzu/pull/1036) wektoryzuje tę redukcję (`Fragment::reduce_k_slices`). Rdzeń small-batch przed M5 też ma 4 simdgroup wzdłuż K ([T30](#t30-mnożenie-dla-małego-m-kafelek-bm8-batched-gemv-i-rdzeń-small-batch-przed-m5)).
4. Hamulce: [#1314](https://github.com/trymirai/uzu/pull/1314) („No split-K once tiles fill cores”, „Lower int8 split-K targets”) i [#1359](https://github.com/trymirai/uzu/pull/1359) („the split-K reduce costs more than the short K slices save, so W2 GEMMs run unsplit”).

W HEAD (`gemm/selection.rs::select_split_k`, `gemm/policy.rs::split_k_target_tiles`) cel to 512 kafelków dla aktywacji bf16, 256 dla int8 i 512 albo 1024 dla int8 z kafelkiem 32×64 (W4, W8). `split_k = cel / base_tiles`, nie więcej niż K / align, gdzie align to co najmniej 128. Bez podziału: kafelek 1×1×4, gdy kafelków jest co najmniej `gpu_core_count` (komentarz: „once every core has a tile, a split across threadgroups only adds the partial buffer and the reduce dispatch”), W8 32×64 z jednym blokiem wierszy i kafelki K-split dla W2. Reguła działa w obu silnikach, także na M1–M4 dla wag kwantyzowanych.

**Efekt.**

- PR #481 porównuje uzu z MLX, a nie stan przed i po, i miesza split-K z nowym wyborem kafelków i rozpakowaniem 4-bit. Prompt t/s, uzu wobec MLX: Qwen3.5-0.8B INT4 „Apple M4 Max” „7743.5” wobec „4254.3” („1.82x”); Qwen3.5-0.8B INT8 „Apple M4” „2285.9” wobec „1974.4” („1.16x”); Qwen3.5-2B INT4 „Apple A18 Pro” „404.3” wobec „438.2” („0.92x”).
- PR #1314 (sprzęt niepodany): „Batch-2 g64: 1.03–1.12× → 0.88–1.00×”, „Batch 1 unchanged”. Interpretacja z notatek: stosunek czasu do punktu odniesienia, mniej znaczy lepiej.
- PR #1359 (ms na krok, sprzęt niepodany): „W2 no split-K + conv no copy | Drops 30 draft dispatches | −0.08 | 0.6 %”.
- #253, #893 i #1036 nie podają pomiarów.

**Koszty i ograniczenia.** Bufor scratch `split_k · M · N` sum częściowych i drugi dispatch. Bias działa tylko przy N % 4 == 0 i typie wag równym typowi wyjścia. Redukcja kosztuje więcej, niż daje podział, gdy kafelki już pokrywają rdzenie (#1314) albo plasterki K są krótkie (W2, #1359). Interpretacja: inna kolejność sumowania po K zmienia wynik w ostatnich bitach float.

**Jak przenieść do innych silników.** Liczyć liczbę kafelków wyjścia i porównywać ją z liczbą rdzeni GPU; dzielić K tylko wtedy, gdy kafelków jest za mało, a każda część ma co najmniej kilka kroków K. Sumy częściowe trzymać w F32. Przy małym M najpierw spróbować podziału K między simdgroup jednej threadgroup, bo nie wymaga drugiego dispatchu.

**Przydatność dla unpolar.** Częściowa. Na iPhonie mnożenia liczy CPU (Accelerate albo ggml-cpu na 4 wątkach), więc problem niedociążonych rdzeni GPU tam nie występuje. Na Macu `kernel_mul_mm` w b12110 uruchamia siatkę (tokeny / 32) × (wiersze wag / 64) bez podziału K ([raport llama.cpp, T51](ggml-org--llama.cpp.md#t51-mnożenia-macierzy-na-metalu-simdgroup-mul_mm-few-row-mma-mat-vec-i-kernele-q8_0)). Interpretacja: pytanie ma 38–80 tokenów, więc macierz o 1 024 wierszach wyjścia daje 16 × 2–3 = 32–48 threadgroup; reguły HEAD uzu podzieliłyby taki GEMM przy K = 1 024 nawet na 8 części, z buforem 8 · 80 · 1 024 · 4 B = 2,62 MB. Czy GPU M4 jest przy tym niedociążone, nikt nie zmierzył. Kroki:

1. Na MacBooku Air M4 nagrać ślad GPU pytania i elementu i porównać czas `kernel_mul_mm_q8_0_f32` na token w pytaniu i w elemencie. Dalej iść tylko wtedy, gdy pytanie jest na token wyraźnie wolniejsze (próg roboczy: 1,5 raza).
2. W kopii b12110 (karta O12) dodać do `kernel_mul_mm` podział siatki na części K, sumy F32 do bufora i osobny kernel redukcji, włączane tylko przy liczbie threadgroup poniżej progu wyznaczonego z liczby rdzeni GPU.
3. Zmierzyć na Macu trzy świeże procesy: p95 ms na element, pik `phys_footprint` (limit 730 MB) i odczyty w granicy 0,01 od niezmienionego buildu b12110 na Macu.

### T34. Przepakowanie układu wag przy ładowaniu: kafelki MXU i przeplecione wiersze

![T34: Przepakowanie układu wag przy ładowaniu: kafelki MXU i przeplecione wiersze](trymirai--uzu/t34.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`4978ea27a1f0`](https://github.com/trymirai/uzu/commit/4978ea27a1f0f366043ba6dcd07eb6c349d97632) wprowadzenie: XOR kodów na kody ze znakiem przy ładowaniu, [`86334b4c0558`](https://github.com/trymirai/uzu/commit/86334b4c055880fa3447c72e0cbfbb56deafebc8) wprowadzenie układu MXU-tiled, [`1763a366c048`](https://github.com/trymirai/uzu/commit/1763a366c048e2065343619a28524d493faf5391) rozszerzenie na untied readout, [`3909d5b52124`](https://github.com/trymirai/uzu/commit/3909d5b521243edeccafb771a404706d221bc8a2) rozszerzenie: GEMV MXU-tiled dla 2 bitów, [`48d8469b327a`](https://github.com/trymirai/uzu/commit/48d8469b327a69e528e516d7a28dc1de475b8450) wprowadzenie przeplecionych wierszy W4, [`f3c43695d32b`](https://github.com/trymirai/uzu/commit/f3c43695d32bdaa0ae3927757a7cbd6f0382472c) poprawka routingu GEMV MXU-tiled, [`d2068a7c36fe`](https://github.com/trymirai/uzu/commit/d2068a7c36fe8671ddfb379dce7b20ef3a0a98ca) rozszerzenie przeplecionych wierszy na W4 symetryczne |
| PR | [#649](https://github.com/trymirai/uzu/pull/649), [#951](https://github.com/trymirai/uzu/pull/951), [#1027](https://github.com/trymirai/uzu/pull/1027), [#1089](https://github.com/trymirai/uzu/pull/1089), [#1100](https://github.com/trymirai/uzu/pull/1100), [#1164](https://github.com/trymirai/uzu/pull/1164), [#1219](https://github.com/trymirai/uzu/pull/1219) |
| unpolar | **brak**: przepakowanie wag przy ładowaniu jest wykluczone (PERF-08, `use_extra_bufts = false`), a oba układy służą ścieżkom spoza unpolar: int8 na MXU M5/A19 i decode wag 4-bitowych przed M5 (PR #1100: +11% decode TPS na M4) |

**Problem.** Wagi zapisane wiersz po wierszu (`[N, K]`) nie pasują do tego, jak wątki czytają fragmenty kafla. Lane kernela MMA potrzebuje bajtów z kilku wierszy naraz, więc przy układzie wierszowym robi wiele krótkich odczytów zamiast jednego wektorowego.

**Mechanizm.** W HEAD `layout::prepare` (`metal/kernel/matmul/layout/mod.rs`) przy ładowaniu wybiera układ każdej macierzy i „Relays the weights in place”: jeden command buffer, na którego koniec loader czeka (`wait_until_completed`). Skale zostają bez zmian, a układ jest prywatny dla backendu Metal, więc CPU czyta wiersze.

1. Kody ze znakiem: od [#649](https://github.com/trymirai/uzu/pull/649) wagi warstw z RHT na urządzeniach z MXU dostają XOR `0x88` (U4) albo `0x80` (U8). W HEAD `mxu_tiled::prepare` robi to na CPU słowami u64 (`*word ^= 0x8080_8080_8080_8080`) dla wag 8-bitowych, zanim GPU przestawi bajty.
2. `MxuTiled` ([#951](https://github.com/trymirai/uzu/pull/951)): gdy kształt kwalifikuje się do aktywacji int8 ([T14](#t14-kwantyzacja-aktywacji-do-int8-a8w8-a8w4-i-iloczyny-int8-na-mxu)), `gemm_prepare_b_layout.metal` permutuje bloki po 32 wiersze (16 dla 2 bitów, `MXU_TILED_BLOCK_ROWS`) tak, że fragment kafla jednego lane’a to ciągłe bajty; w #951 były to 32 bajty, czyli dwa odczyty `uint4` (`Int8Cursor::load`). Ten układ czyta GEMM int8 i blokowy GEMV `gemv_mxu_tiled.metal` (8 bitów, od [#1089](https://github.com/trymirai/uzu/pull/1089) też 2 bity). Wagi, których nie da się tak ułożyć, nie dostają aktywacji int8 („decline int8 activations for untileable weights”). [#1164](https://github.com/trymirai/uzu/pull/1164) poprawił błąd, w którym szybki GEMV wybierano dla wag 4-bitowych; teraz wymaga m.in. `bits == 8`, wariantu symetrycznego, `m == 1` i `n >= 32*gpu_core_count`.
3. [#1027](https://github.com/trymirai/uzu/pull/1027) scalił `prepare_a8` i osobne `optimize_weights_layout` w `prepare_a8_matmul`. Wcześniej `UntiedReadout` wołał tylko `prepare_a8`, więc LM head liczył się na int8, ale na nieprzepakowanych wagach; teraz dostaje ten sam układ co inne projekcje A8.
4. `InterleavedRows` ([#1100](https://github.com/trymirai/uzu/pull/1100)): tylko bez MXU, dla wag 4-bitowych małych batchy ([T30](#t30-mnożenie-dla-małego-m-kafelek-bm8-batched-gemv-i-rdzeń-small-batch-przed-m5)): „32-row strips, word j of rows ordered 0, 8, 16, 24 | 1, 9, 17, 25 | ... so a GEMM lane's 4 rows are one uint4” (`interleaved_rows_layout.h`, `prepare_interleaved_rows.metal`). [#1219](https://github.com/trymirai/uzu/pull/1219) objął nim wariant symetryczny W4.

**Efekt.**

- PR #1100: „on M4 decode TPS +11%, on M1 decode TPS +~25%” (model niepodany).
- Opis PR #951 to sam obrazek; #649 mierzy cały zestaw zmian A8W4 (zob. [T14](#t14-kwantyzacja-aktywacji-do-int8-a8w8-a8w4-i-iloczyny-int8-na-mxu)); #1027, #1089, #1164 i #1219 nie podają pomiarów.

**Koszty i ograniczenia.** Jednorazowy przebieg przy ładowaniu dla każdej macierzy, także dla dużej macierzy readoutu, plus XOR po stronie CPU. Przestawienie w miejscu nie podwaja pamięci, ale wymaga zapisywalnego bufora z wagami. Układ wiąże wagi z rodziną kerneli: każdy kernel czytający te wagi musi znać układ, a #1164 pokazuje, że błąd routingu wybiera kernel dla złych wag.

**Jak przenieść do innych silników.** Przy ładowaniu ułożyć kody tak, żeby fragment lane’a był jednym odczytem wektorowym, robić to w miejscu, a o układzie decydować tą samą regułą co o kernelu, z wierszowym układem jako zapasowym. uzu przeniósł też część przekształceń z ładowania do konwertera modelu ([T35](#t35-format-modelu-0170-parametry-kwantyzacji-zapisane-w-układzie-natywnym-dla-kerneli)). llama.cpp ma odpowiednik na CPU: repacking do dodatkowych typów buforów ([raport llama.cpp, T15](ggml-org--llama.cpp.md#t15-repacking-wag-na-cpu-przeplecione-bloki-i-kernele-gemvgemm-jako-dodatkowy-typ-bufora)).

**Przydatność dla unpolar.** Brak. PERF-08 wyklucza repacking wag w pamięci, a unpolar ustawia `use_extra_bufts = false`. Interpretacja: przestawienie w miejscu wag z mmap zamieniłoby czyste strony pliku w brudne strony anonimowe, liczone do `phys_footprint`, przy GGUF `pico-t` 575 619 136 bajtów i limicie 130 MB. Oba układy obsługują ścieżki, których unpolar nie używa: int8 na MXU (M5/A19 GPU) i decode wag 4-bitowych przed M5; jedyny pomiar (PR #1100) dotyczy decode TPS z wagami W4, więc nie uzasadnia zmiany reguły.

### T35. Format modelu 0.17.0: parametry kwantyzacji zapisane w układzie natywnym dla kerneli

![T35: Format modelu 0.17.0: parametry kwantyzacji zapisane w układzie natywnym dla kerneli](trymirai--uzu/t35.svg)

| | |
| --- | --- |
| Kategoria | `loading-startup` |
| Commity | [`2095266fa727`](https://github.com/trymirai/uzu/commit/2095266fa72793f2fb3844662a06c9a5f1ea51c0) wprowadzenie: format 0.17.0, układ parametrów wynikający z orientacji wag, usunięcie transpozycji przy ładowaniu i cache skal (squash #827) |
| PR | [#863](https://github.com/trymirai/uzu/pull/863) |
| unpolar | **brak**: GGUF Q8_0 trzyma skalę fp16 w każdym bloku 32 wag, a llama.cpp czyta te bloki prosto ze zmapowanego pliku, bez transpozycji ani repackingu przy ładowaniu |

**Problem.** Kwantyzowana macierz to kody i parametry grup (skala, bias albo zero-point). Jeśli plik trzyma parametry w innej kolejności, niż czyta je kernel, silnik musi je transponować przy ładowaniu (dodatkowe przejście po danych) albo kernel musi czytać je z krokiem i buforować (cache skal). Przed #863 loader uzu czytał skale jako `[wiersze, grupy]` (`weight_matrix.rs` u rodzica commita), a GEMM miał cache skal.

**Mechanizm.** PR #863 to squash #827 „A8W8/4 optimizations and improvements” i podbicie wersji toolchainu i formatu modelu do 0.17.0 (`utils/version.rs`). Punkty z opisu:

1. „Support native quantization parameter layouts - Delete load time transpose” oraz „Describe weight and quantization-parameter layouts independently”.
2. „derive quantization parameter layout from weights”: parametry ładują się w układzie wynikającym z orientacji wag, a GEMV gęsty i gathered czyta natywny układ `GroupOutput`. W HEAD (`encodable_block/weight_matrix.rs`) `Layout::OutputInput` daje `QuantParamsLayout::GroupOutput`, a `Layout::InputOutput` daje `QuantParamsLayout::OutputGroup`.
3. „Read group-major weight metadata directly and remove the scale cache” (usunięty `gemm/common/quantized/cache.h`) oraz „Fold zero-point correction into the integer drain.”
4. „Use nibble-grouped activations with canonical W4 weights - remove load-time interleave”: przy A8W4 to aktywacje są grupowane pod kolejność nibbli, a wagi W4 zostają w kanonicznym układzie ([T14](#t14-kwantyzacja-aktywacji-do-int8-a8w8-a8w4-i-iloczyny-int8-na-mxu)).

Z opisu nie wynika, czy transpozycja parametrów i przeplot W4 przy ładowaniu były na main przed #863: wcześniejsze punkty tego samego squasha je dodają („Support group major quantization metadata transpose/read”, „Interleave and sign-adjust W4 codes during parallel A8 storage preparation”). Pewne jest usunięcie cache skal: `gemm/common/quantized/cache.h` znika względem rodzica commita.

Osobną sprawą jest przepakowanie wag pod kafelki MXU przy ładowaniu ([T34](#t34-przepakowanie-układu-wag-przy-ładowaniu-kafelki-mxu-i-przeplecione-wiersze)), które ten format zostawia.

**Efekt.**

- Squash #827: „Reduce metallib size from 119.9 MB to 49.6 MB and remove 96 entry points.” (dotyczy przebudowy harmonogramu integer GEMM z tego samego squasha; [T37](#t37-rozmiar-metallib-i-czas-budowania-przycinanie-wariantów-kompresja-i-sharding)).
- Commity i PR nie podają czasu ładowania ani szybkości.

**Koszty i ograniczenia.** Zmiana formatu wymaga ponownej konwersji modeli. Kernele muszą obsługiwać oba układy parametrów zamiast jednego kanonicznego z transpozycją przy ładowaniu, a decyzja o układzie przechodzi do konwertera. Interpretacja: mniej przejść po wagach przy ładowaniu i mniejszy metallib do wczytania.

**Jak przenieść do innych silników.** Układ danych ustalać w konwerterze: zapisać parametry w kolejności, w jakiej czyta je kernel, albo wyprowadzić ją z orientacji wag, żeby ładowanie było samym odczytem lub mapowaniem pliku. Przy ładowaniu sprawdzać układ i odrzucać niezgodny plik, zamiast cicho transponować.

**Przydatność dla unpolar.** Brak. W GGUF blok Q8_0 to 34 bajty: skala fp16 i 32 kody int8, a kernele CPU llama.cpp czytają te bloki wprost ze zmapowanego pliku ([raport llama.cpp, T5](ggml-org--llama.cpp.md#t5-ładowanie-wag-mmap-formaty-ggjt-i-gguf-direct-io-i-leniwe-odczyty-tensorów)). unpolar wyłącza repacking (`use_extra_bufts = false`, [raport llama.cpp, T15](ggml-org--llama.cpp.md#t15-repacking-wag-na-cpu-przeplecione-bloki-i-kernele-gemvgemm-jako-dodatkowy-typ-bufora)), więc przy ładowaniu nie ma transpozycji do usunięcia i koszt pierwszego elementu (karta O13) jej nie zawiera. Część A8W4 dotyczy wag 4-bitowych, zakazanych w unpolar, a metallib dotyczy tylko Metalu w uzu.

### T36. Specjalizacja kerneli przez function constants w DSL kerneli

![T36: Specjalizacja kerneli przez function constants w DSL kerneli](trymirai--uzu/t36.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`ea165b72c9be`](https://github.com/trymirai/uzu/commit/ea165b72c9be07bcd08eb7e3e33bacead33ec83a) wprowadzenie: pierwsze function constants (`has_bias`), [`548d14416283`](https://github.com/trymirai/uzu/commit/548d14416283237d2ef755b9410eaf710893c8e5) rozszerzenie: DSL z `SPECIALIZE` i wieloma specjalizacjami, [`10b86ceca51c`](https://github.com/trymirai/uzu/commit/10b86ceca51ca482b7519e2b69eb1713d966357a) matmul w DSL: rozmiary kafelków jako specjalizacje, [`fff0a55290d0`](https://github.com/trymirai/uzu/commit/fff0a55290d05c2beb21dda48bee38633713bab7) poprawka: rozgałęzienie na szablony kompilowane, [`ede4975a8811`](https://github.com/trymirai/uzu/commit/ede4975a88110c6af49f0f976157373200802b5f) rozszerzenie: tryb kwantyzacji embeddingu, [`c6d1c8232a47`](https://github.com/trymirai/uzu/commit/c6d1c8232a47667f94334e8e87ba3aa25debdb55) rozszerzenie: RMSNorm `full_layer`, [`9d5c787f7afb`](https://github.com/trymirai/uzu/commit/9d5c787f7afb18e659fcbbb6df733ac3c44a98fd) rozszerzenie: `THREADS` i `GROUPS` zależne od wariantów, [`4d0861105cd3`](https://github.com/trymirai/uzu/commit/4d0861105cd341892a9ba1c03ce83832e481fa03) rozszerzenie: `in_place` z `OPTIONAL`, [`112c12356a82`](https://github.com/trymirai/uzu/commit/112c12356a82cc5ec6c3b5075f87f979ae0f59cd) strojenie: typ aktywacji `GatedActMul` |
| PR | [#94](https://github.com/trymirai/uzu/pull/94), [#154](https://github.com/trymirai/uzu/pull/154), [#213](https://github.com/trymirai/uzu/pull/213), [#255](https://github.com/trymirai/uzu/pull/255), [#267](https://github.com/trymirai/uzu/pull/267), [#327](https://github.com/trymirai/uzu/pull/327), [#339](https://github.com/trymirai/uzu/pull/339), [#457](https://github.com/trymirai/uzu/pull/457), [#1359](https://github.com/trymirai/uzu/pull/1359) |
| unpolar | **brak**: backend Metal w llama.cpp już specjalizuje kernele przez function constants i tworzy pipeline'y leniwie, a jedyny pomiar uzu to 0,05 ms kroku decode (0,4%) |

**Problem.** Jeden kernel ma wiele odmian: typ danych, obecność biasu, typ aktywacji, rozmiar kafelka, tryb kwantyzacji. Parametr w czasie działania zostawia w pipeline kod wszystkich odmian, a osobna funkcja na każdą kombinację powiększa bibliotekę i czas budowania. Function constants w Metalu to trzecia droga: wartości podane przy tworzeniu pipeline'u, po których kompilator Metal usuwa martwe gałęzie.

**Mechanizm.**

1. [#94](https://github.com/trymirai/uzu/pull/94): pierwsze ręcznie pisane function constants, `has_bias` dla prefillu i decode `short_conv` oraz `conv1d_scan`. Cztery pipeline'y w cache zamiast dwóch, bufor biasu przypinany tylko wtedy, gdy istnieje; małe argumenty tylko do odczytu przechodzą z `device` do `const constant`.
2. DSL (merge [#154](https://github.com/trymirai/uzu/pull/154), w HEAD `backends/metal/kernel/common/dsl.h`): `VARIANTS` i `AUTOVARIANTS` (instancje szablonu przy kompilacji), `CONSTRAINT`, `SPECIALIZE`, `AUTOSPECIALIZE` i `SPECIALIZE_IF` (function constants: pipeline budowany w czasie działania dla każdej wartości i trzymany w cache), `OPTIONAL(expr)` (argument-bufor przypinany tylko, gdy wyrażenie jest prawdziwe) oraz `AXIS`, `GROUPS`, `THREADS`, `THREADGROUP`. Skrypt budowania parsuje AST z clanga (`build/metal/ast.rs`) i generuje bindingi Rust z kluczem cache pipeline'u, który zawiera wartości specjalizacji.
3. [#213](https://github.com/trymirai/uzu/pull/213): rozmiary kafelka GEMM ze „steel” MLX (`block_rows`, `block_cols`, `block_depth`, `warps_per_row/col`, `align_m/n/k`) stają się `SPECIALIZE` jednego kernela `MatmulGemm` zamiast ok. 24 funkcji `steel_gemm_*` na typ danych.
4. [#255](https://github.com/trymirai/uzu/pull/255) („fix matmul perf”): port do DSL przekazywał rozmiary kafelka jako wartości do loaderów bez szablonu (`BlockLoader<T>(..., BM, BK, ...)`). Poprawka zostawia function constants, ale rozgałęzia się na nich do szablonów `gemm_dispatch<T, BM, BN, BK, WM, WN, MN_aligned, K_aligned>` (makro `GEMM_DISPATCH` dla 7 kształtów kafelka). Po specjalizacji kompilator zostawia jedną gałąź o stałych wymiarach.
5. Kolejne specjalizacje: `QuantizationMode` (#267), `full_layer` w RMSNorm (#327), trzy kernele QMM scalone w jeden (#339), `in_place` z `OPTIONAL(!in_place)` (#457), typ aktywacji `GatedActMul` (#1359). W HEAD `GatedActMul` ma 12 parametrów `SPECIALIZE` i 12 buforów lub stałych `OPTIONAL`. Backend CPU ma te same atrybuty w Rust, a Slang dla Vulkana `[[Specialize]]` ([T58](#t58-backend-vulkan-kernele-slang-planner-matmul-i-cooperative-matrix-int8-oraz-fp16)).

**Efekt.**

- Commit [`112c12356a82`](https://github.com/trymirai/uzu/commit/112c12356a82cc5ec6c3b5075f87f979ae0f59cd): „GatedActMul took its activation type as a runtime constant, so every pipeline carried the whole activation switch (SiLU, both GELUs, softplus, sigmoid): about 760 instructions, 114 of them control flow, against about 80 for an activation transform of the same shape.”
- PR #1359 (sprzęt niepodany w tabeli; inny punkt tego commita mierzy na „M5 Pro”): „GatedActMul specialization | No runtime activation switch | −0.05 | 0.4 %” w ms na krok, przy całym PR „main | 14.04 ms” → „this branch | 13.23 ms”.
- PR #255 i pozostałe commity nie podają liczb.

**Koszty i ograniczenia.** Każda kombinacja wartości to osobny pipeline kompilowany przy pierwszym użyciu, więc pierwszy przebieg płaci za kompilację. `VARIANTS` kosztują rozmiar biblioteki i czas budowania ([T37](#t37-rozmiar-metallib-i-czas-budowania-przycinanie-wariantów-kompresja-i-sharding)). #255 pokazuje granicę metody: function constant pomaga tylko wtedy, gdy kod pod nią ma wymiary znane kompilatorowi (pętle o stałych granicach, tablice w rejestrach).

**Jak przenieść do innych silników.** Flagi i enumy, które włączają lub wyłączają gałęzie, przekazywać jako function constants (w Vulkanie: specialization constants), a wymiary kafelka zostawić w szablonach, do których specjalizacja tylko wybiera gałąź. Klucz cache pipeline'u musi zawierać wartości specjalizacji. Po każdym przeniesieniu kernela do nowego mechanizmu trzeba powtórzyć benchmark. Interpretacja: regresja naprawiona w #255 dotyczyła tylko czasu (tytuł „fix matmul perf”), więc same testy poprawności jej nie wykrywały.

**Przydatność dla unpolar.** Brak. Function constants są mechanizmem Metalu, a na iOS unpolar liczy na CPU. Na Macu backend Metal w b12110 już tworzy pipeline dla każdej specjalizacji przy pierwszym użyciu i zapamiętuje go po nazwie ([raport llama.cpp, T56](ggml-org--llama.cpp.md#t56-biblioteka-shaderów-metal-kompilacja-przy-starcie-i-pipeliney-przy-pierwszym-użyciu)), a np. SiLU w SSM_CONV jest włączane function constant ([T53](ggml-org--llama.cpp.md#t53-fuzje-operacji-w-backendzie-metal-ssm_conv-z-silu-gdn-z-kopią-stanu-normy-i-łańcuchy-dodawań)). Jedyny pomiar uzu to 0,05 ms na kroku decode 14,04 ms.

### T37. Rozmiar metallib i czas budowania: przycinanie wariantów, kompresja i sharding

![T37: Rozmiar metallib i czas budowania: przycinanie wariantów, kompresja i sharding](trymirai--uzu/t37.svg)

| | |
| --- | --- |
| Kategoria | `build` |
| Commity | [`aee00c82a3c0`](https://github.com/trymirai/uzu/commit/aee00c82a3c0f8592f76647baa8948d3164922ec) wprowadzenie przycinania wariantów, [`5579675760eb`](https://github.com/trymirai/uzu/commit/5579675760eb7c9e0fc0e500922a3e88b7651f60) metallib na plik źródłowy, [`ba3a8357ca85`](https://github.com/trymirai/uzu/commit/ba3a8357ca851a71d75469028ee76ff76530d1cf) kompresja zstd w buildach release, [`45ab1a2a919d`](https://github.com/trymirai/uzu/commit/45ab1a2a919dafb94f2badc67d75c3280185853c) dokładniejszy klucz cache budowania, [`0cf3b02fe0f6`](https://github.com/trymirai/uzu/commit/0cf3b02fe0f65504ab4c8ea18c3710f7be1ff3cb) sharding wariantów, [`31d937305cce`](https://github.com/trymirai/uzu/commit/31d937305cce1e4ba91a70beff0584f015f22b90) przycinanie przy przeszukiwaniu z nawrotami, [`88b652c9823a`](https://github.com/trymirai/uzu/commit/88b652c9823a2ec09fd75381f9891a0f85f0b535) LZFSE zamiast zstd, [`fd0674445f3b`](https://github.com/trymirai/uzu/commit/fd0674445f3b836420fd25329c22cf21322952da) Rayon zamiast Tokio, [`d4e7d6478152`](https://github.com/trymirai/uzu/commit/d4e7d6478152bef51b4e644c0fe8d9523d92026b) pipeline'y przez `MTL4Compiler`, [`6c4fa4f04e83`](https://github.com/trymirai/uzu/commit/6c4fa4f04e8361a0ec0bf0414ea68b552f9c57f1) usunięcie nieużywanych kształtów, [`401d4d9e30ed`](https://github.com/trymirai/uzu/commit/401d4d9e30ed32d4be4b84a1fb3ba63d1c3877bf) revert `MTL4Compiler`, [`6d966161514d`](https://github.com/trymirai/uzu/commit/6d966161514d6905ef7682ff3c69709673746e1f) usunięcie matmul f32, [`00062e72ae08`](https://github.com/trymirai/uzu/commit/00062e72ae08cdbf1b51e22d3b0f8186676275fe) przywrócenie wyjścia f32 |
| PR | [#462](https://github.com/trymirai/uzu/pull/462), [#660](https://github.com/trymirai/uzu/pull/660), [#662](https://github.com/trymirai/uzu/pull/662), [#757](https://github.com/trymirai/uzu/pull/757), [#758](https://github.com/trymirai/uzu/pull/758), [#790](https://github.com/trymirai/uzu/pull/790), [#843](https://github.com/trymirai/uzu/pull/843), [#867](https://github.com/trymirai/uzu/pull/867), [#896](https://github.com/trymirai/uzu/pull/896), [#905](https://github.com/trymirai/uzu/pull/905), [#931](https://github.com/trymirai/uzu/pull/931), [#1026](https://github.com/trymirai/uzu/pull/1026), [#1029](https://github.com/trymirai/uzu/pull/1029) |
| unpolar | **brak**: zyski to rozmiar binarki i czas budowania, a na iOS unpolar w ogóle nie linkuje Metalu; jedyna dźwignia w czasie działania, prekompilowany metallib, jest już opcją buildu llama.cpp |

**Problem.** Każda kombinacja parametrów `VARIANTS` w DSL ([T36](#t36-specjalizacja-kerneli-przez-function-constants-w-dsl-kerneli)) to osobna funkcja Metal kompilowana przy budowaniu. Iloczyn typów danych, kafelków, trybów kwantyzacji i liczby bitów rośnie szybko: binarka `cli` miała 95 MB (PR #662), a czysty build trwał 277 s przy 13,9 GB RSS (PR #790).

**Mechanizm.**

1. Mniej wariantów. [#462](https://github.com/trymirai/uzu/pull/462): matmul bez f16 (tylko bf16 i f32), bez kafelka `T64x64x64_2x2`, z klauzulami `CONSTRAINT(...)`, np. `BT != "float" || (AT == "float" && DT == "float")`, które blokują niepoprawne kombinacje. [#905](https://github.com/trymirai/uzu/pull/905): usunięte nieużywane kształty GEMM, zero-pointy int8, pakowanie 3/5/6-bit i konwertery magic-number (181 linii dodanych, 629 usuniętych). [#1026](https://github.com/trymirai/uzu/pull/1026) usunął matmul f32, a [#1029](https://github.com/trymirai/uzu/pull/1029) przywrócił wyjście f32 i GEMV f32 z ograniczeniem `Input == "float" || Input == T`. Interpretacja: wyjście f32 zostało dla logitów.
2. Pakowanie. [#660](https://github.com/trymirai/uzu/pull/660): każdy plik `.metal` daje własny metallib osadzony przez `include_bytes!`. W HEAD `MetalContext::library` tworzy bibliotekę przy pierwszym kernelu z danego pliku i trzyma ją w cache po adresie osadzonych danych. [#662](https://github.com/trymirai/uzu/pull/662): buildy release (`OPT_LEVEL` 3, s, z) kompresują metallib zstd na poziomie 22 i rozpakowują przy ładowaniu biblioteki. [#843](https://github.com/trymirai/uzu/pull/843) zastępuje zstd kodekiem LZFSE z systemowego `libcompression` (`compression_encode_buffer`/`compression_decode_buffer`, 4-bajtowy nagłówek rozmiaru) i usuwa zależność.
3. Budowanie. [#758](https://github.com/trymirai/uzu/pull/758): warianty jednego źródła dzielone na shardy po 8–64 wariantów (ok. jeden shard na rdzeń CPU), każdy kompilowany do `*.shard{i}.metallib`; w czasie działania shard to `xxh3_64(entry_name) % num_shards`. [#790](https://github.com/trymirai/uzu/pull/790): kombinacje wariantów powstają przez przeszukiwanie z nawrotami (`build/metal/variant_combinations.rs`), które odcina gałąź, gdy dotychczasowe wybory łamią ograniczenie; wcześniej generator tworzył w pamięci wszystkie kombinacje i odrzucał niepoprawne w Rhai. [#867](https://github.com/trymirai/uzu/pull/867): Rayon zamiast Tokio. [#757](https://github.com/trymirai/uzu/pull/757): klucz cache to blake3 z `Cargo.toml` i źródeł skryptu budowania, a nie z jego binarki.
4. [#896](https://github.com/trymirai/uzu/pull/896) tworzył pipeline'y przez `MTL4Compiler` (`MTL4LibraryFunctionDescriptor`, `MTL4SpecializedFunctionDescriptor`, `MTL4ComputePipelineDescriptor`). Sześć dni później [#931](https://github.com/trymirai/uzu/pull/931) to wycofał: „It appears to break apple's broken profiling even more than it already is”. W HEAD działa klasyczna ścieżka z function constants.

**Efekt.**

- PR #662: „95MB => 44MB target/release/cli”.
- PR #790, para buildów `cargo build -p uzu-engine` po `cargo clean`, sprzęt niepodany: „real 277.36” → „real 145.38”, „maximum resident set size” 13878444032 → 4492754944; „wall time fell by 47.6% and maximum RSS by 67.6%”; „GEMV shrinks from 9,676,800 candidate combinations to 462 emitted variants; GEMM shrinks from 168,960 to 982”. Wynik identyczny: „the same 102 metallib shard paths, the same 1,720 exported Metal functions”.
- PR #867, „On m1 max”: bez Tokio „real 98.59 user 657.40”, z Tokio „real 106.27 user 728.97”.
- Czasu ładowania bibliotek żaden commit nie mierzy.

**Koszty i ograniczenia.** Rozpakowanie i utworzenie biblioteki przesuwa się na pierwsze użycie kernela z danego pliku lub sharda, a kompresja działa tylko w release. Usunięte typy (f16, matmul f32) wymagają konwersji modeli w tych formatach.

**Jak przenieść do innych silników.** Generować kombinacje szablonów przeszukiwaniem z odcinaniem po ograniczeniach zamiast filtrowania pełnego iloczynu; kompilować shardy równolegle; ładować biblioteki leniwie przy pierwszym kernelu; kompresować artefakty release kodekiem systemu (na Apple LZFSE, bez nowej zależności).

**Przydatność dla unpolar.** Brak. Build iOS nie linkuje Metalu. Na macOS limit artefaktu to 900 MB, a GGUF `basal-omni-pico` ma 811 843 104 bajty. Interpretacja: na resztę zostaje ok. 88 MB, a osadzenie źródeł shaderów kosztuje w llama.cpp kilka MB (PR #24021 w llama.cpp: „2.93 MB” → „6.09 MB” binarki testowej), więc kompresja nie jest potrzebna. Czas budowania nie wpływa na czas elementu. Jedyna dźwignia w czasie działania, czyli prekompilowany metallib zamiast kompilacji źródeł w każdym świeżym procesie, jest już opcją buildu llama.cpp (`GGML_METAL_EMBED_LIBRARY=OFF`, [raport llama.cpp, T56](ggml-org--llama.cpp.md#t56-biblioteka-shaderów-metal-kompilacja-przy-starcie-i-pipeliney-przy-pierwszym-użyciu), z krokiem dla karty O13). uzu dokłada do niej leniwe ładowanie per plik i kompresję, ale bez pomiaru czasu ładowania.

### T38. Rozgrzewka przy ładowaniu: przebiegi na pusto, preheat kerneli i krótka sesja rozgrzewkowa

![T38: Rozgrzewka przy ładowaniu: przebiegi na pusto, preheat kerneli i krótka sesja rozgrzewkowa](trymirai--uzu/t38.svg)

| | |
| --- | --- |
| Kategoria | `loading-startup` |
| Commity | [`4dfd4df11c7e`](https://github.com/trymirai/uzu/commit/4dfd4df11c7ebf9b22eabea50c37384d1055f9f9) usunięcie dwóch przebiegów rozgrzewkowych na pustych tokenach, [`2a8ef0255e7d`](https://github.com/trymirai/uzu/commit/2a8ef0255e7d4a0f6ba6147e902fa5300d31e797) preheat zawężony do wariantów kerneli wybieranych dla kształtów warstwy, [`f0c3f4d45fcd`](https://github.com/trymirai/uzu/commit/f0c3f4d45fcda4419ad6c5fbcda2896d88bcc902) zastąpienie preheatu krótką sesją rozgrzewkową |
| PR | [#252](https://github.com/trymirai/uzu/pull/252), [#510](https://github.com/trymirai/uzu/pull/510), [#521](https://github.com/trymirai/uzu/pull/521) |
| unpolar | **częściowa**: świeży proces jest o ok. 14% wolniejszy niż ciepły (M27i, karta O13), ale na iOS nie ma kompilacji shaderów, a rozgrzewka pomoże tylko wtedy, gdy zdąży przed pierwszym elementem |

**Problem.** Pierwsze zapytanie po załadowaniu modelu płaci koszty jednorazowe: kompilację pipeline'ów Metal dla wariantów kerneli, które jeszcze nie były użyte, pierwsze odczyty stron wag i alokacje buforów. To wydłuża czas do pierwszego tokenu (TTFT) pierwszego zapytania.

**Mechanizm.** Historia w uzu to trzy podejścia po kolei:

1. Do marca 2026 `LanguageModelGenerator::new` robił dwa przebiegi na pusto, z zerową liczbą tokenów: `warmup(prefill_step_size)` i `warmup(generate_suffix_length)`. PR #252 (2026-03-12) usunął oba przebiegi i flagę `warmup` w `run_model`.
2. Preheat zamiast przebiegów: dla każdej warstwy `preheat_quant_combo` kompilował wszystkie kombinacje kafelka, wyrównania i transformacji wyjścia kwantyzowanego GEMM i GEMV. PR #510 (2026-06-06) zawęził to do wariantów, które funkcje wyboru (`select_quant_tiling`, `select_mxu_quant_tiling`) wybierają dla rzeczywistego `(n, k)` warstwy i próbnych rozmiarów batcha `QUANT_PREHEAT_PROBE_MS = [4096, 128, 48, 8]`, z wyrównaniem liczonym z prawdziwego kształtu i tylko dla jednej rodziny (MXU albo nie-MXU). Testy jednostkowe ograniczają zestaw („expected a tight preheat set”): najwyżej 16 specyfikacji bez MXU i 20 z MXU dla warstwy 3584 × 1024.
3. PR #521 (2026-06-07) usunął cały kod preheatu. `LanguageModelGenerator::warmup` robi teraz prefill `min(64, context - 1)` zerowych tokenów, jeden krok generowania, prefille 65 i 16 tokenów, a potem `reset_state()`. Porażka tylko loguje „model warmup skipped (kernels will compile on first use)”. Ten sam PR tworzy kernele attention tylko dla `config.head_dim` modelu zamiast dla `[64, 128, 256, 512]` razy wariant trie i ring.

W HEAD, po przepisaniu silnika, w plikach `engine/mod.rs`, `engine/language_model/*` i `backends/metal/context.rs` nie ma identyfikatorów `warmup` ani `preheat`. Interpretacja z notatek: pipeline'y kompilują się przy pierwszym użyciu i zostają w cache kontekstu.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Rozgrzewka przenosi kompilację i page faulty z pierwszego zapytania na ładowanie modelu, więc wydłuża ładowanie. Prawdziwe przebiegi pokrywają dokładnie używane warianty, ale kosztują pełne przejścia modelu i ćwiczą tylko wybrane długości (64, 65, 16 i 1 token). Preheat przez wyliczanie wariantów kompiluje także te, które nigdy się nie wykonają; to był powód PR #510.

**Jak przenieść do innych silników.** Gdy kernele mają wiele wariantów kompilowanych w locie, warto rozgrzewać dokładnie te, które wybierze polityka dla kształtów modelu, albo przepuścić kilka krótkich przebiegów o typowych długościach. Kompilację w tle opłaca się robić wtedy, gdy między ładowaniem a pierwszym zapytaniem jest czas.

**Przydatność dla unpolar.** Częściowa. Na iOS (CPU) nie ma kompilacji shaderów, więc koszt pierwszego elementu to page faulty zmapowanych wag, alokacje buforów, start wątków i inicjalizacja Accelerate. Ciepły proces jest ok. 14% szybszy niż świeży (M27i). W llama.cpp b12110 rozgrzewka (dekodowanie BOS i EOS, potem `llama_memory_clear`) jest tylko w `common` (`common.cpp`), a `llama_set_warmup` jest oznaczone jako deprecated z komentarzem „user code should do warmup runs manually”. `BasalRuntime` korzysta z `llama.h`, więc rozgrzewka byłaby jego własnym krokiem. Interpretacja: pomoże tylko wtedy, gdy handler zdąży ją zrobić, zanim przyjdzie pierwszy element; jeśli element przychodzi razem ze startem procesu, rozgrzewka tylko doda czas. Na Macu (Metal) dochodzi kompilacja pipeline'ów przy pierwszym użyciu, więc tam zysk może być większy. Kroki karty O13:

1. Zmierzyć na iPhone Air w trzech świeżych procesach czas od startu handlera do odebrania pierwszego elementu. Bez tego okna rozgrzewka nie ma sensu.
2. Jeśli okno jest: w `BasalRuntime` po załadowaniu modelu zrobić prefill krótkiego, stałego promptu (np. 64 tokeny szablonu) w osobnej sekwencji i ją wyczyścić.
3. Porównać ms pierwszego elementu, pik `phys_footprint` i energię z wariantem bez rozgrzewki; odczyty nie powinny się zmienić, bo stan jest czyszczony.

### T39. Strojenie per urządzenie: od DeviceTier i DeviceProfile do reguł z liczby rdzeni i flagi MXU

![T39: Strojenie per urządzenie: od DeviceTier i DeviceProfile do reguł z liczby rdzeni i flagi MXU](trymirai--uzu/t39.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`9e6fe067b2dd`](https://github.com/trymirai/uzu/commit/9e6fe067b2dd34a50141260dbe5cc3109235ce91) kafelek GEMM według `DeviceType`, [`6b52bd69dd7a`](https://github.com/trymirai/uzu/commit/6b52bd69dd7a2dd1e425db270ec150b29b4b60b6) wprowadzenie: `DeviceTier` i tablice GEMV/QMV, [`8be3a99dae06`](https://github.com/trymirai/uzu/commit/8be3a99dae0622b678928fe7cd42cc8ef67343aa) `DeviceProfile`: generacja × rozmiar, [`968a25e245ee`](https://github.com/trymirai/uzu/commit/968a25e245ee05ad9fe769c1342f28e4c004cd87) kafelek według generacji, [`bd3c8983f5f1`](https://github.com/trymirai/uzu/commit/bd3c8983f5f179066cdf2c24ef794ade4bac8f86) trasy QMV według nazwy układu, [`74cd612b8586`](https://github.com/trymirai/uzu/commit/74cd612b8586a291142c3f3fd8da5e3fa67c8859) poprawka parsera nazw dla iPhone'ów, [`344b78031b23`](https://github.com/trymirai/uzu/commit/344b78031b239111c2a3937107ad334c0893c0f7) usunięcie `DeviceProfile`, [`ece61cb866bf`](https://github.com/trymirai/uzu/commit/ece61cb866bf8f94b9112bf894045347976abde8) usunięcie tablic QMV, [`ea52b58792fe`](https://github.com/trymirai/uzu/commit/ea52b58792fe406ddf5af7f93ab64a98f42b88be) usunięcie kontroli rodziny GPU z wyboru kafelka, [`8c591f0a24bf`](https://github.com/trymirai/uzu/commit/8c591f0a24bf4993f1f13a716aa101688c92a5a8) liczba rdzeni GPU w regule split-K |
| PR | [#253](https://github.com/trymirai/uzu/pull/253), [#529](https://github.com/trymirai/uzu/pull/529), [#731](https://github.com/trymirai/uzu/pull/731), [#742](https://github.com/trymirai/uzu/pull/742), [#741](https://github.com/trymirai/uzu/pull/741), [#780](https://github.com/trymirai/uzu/pull/780), [#779](https://github.com/trymirai/uzu/pull/779), [#1023](https://github.com/trymirai/uzu/pull/1023), [#1061](https://github.com/trymirai/uzu/pull/1061), [#1314](https://github.com/trymirai/uzu/pull/1314) |
| unpolar | **brak**: tablice stroiły GEMV/QMV dla decode i GEMM małego M na GPU, a iOS liczy na CPU; z tej historii przenosi się tylko zasada wyboru ścieżki według cech sprzętu zamiast nazwy układu (karta O06) |

**Problem.** GPU Apple mają od kilku rdzeni (A14, M1) do kilkudziesięciu (Max, Ultra) i różnią się generacją (na M1–M4 bf16 jest emulowane, M5 ma MXU). Najlepszy kafelek GEMV i GEMM zależy od układu, a ręczne tablice trzeba mierzyć na każdym z nich.

**Mechanizm.**

1. [#253](https://github.com/trymirai/uzu/pull/253): kafelek GEMM z `Specialization::select` według `DeviceType` (Integrated, Phone, Unknown albo Desktop).
2. [#529](https://github.com/trymirai/uzu/pull/529): `device_tier.rs` z tierami `Large` (≥ 30 rdzeni GPU), `SmallApple9` (M3/A17 i nowsze), `SmallApple8` (M2/A15/A16) i `SmallLegacy` (M1/A14), z nadpisaniem `UZU_GPU_TIER`. Dla GEMV pełnej precyzji podział K i wiersze na simdgroup zależą od tieru, dla QMV 4-bit są tablice N × K (`QUANT_N_BUCKET_MAXES [512, 2048, 4096, 8192, 16384, 32768]`, `QUANT_K_BUCKET_MAXES [512, 2048, 8192]`). Commit: „Tables fit from a 7-machine cold sweep”.
3. [#731](https://github.com/trymirai/uzu/pull/731): `device_profile.rs` z `DeviceGeneration {Legacy, Apple8, Apple9, M5Plus}` × `DeviceSize {Small, Large}`; MXU jest sprawdzane najpierw, bo „M5 also reports Apple9”. [#742](https://github.com/trymirai/uzu/pull/742) wybiera na Legacy/Apple8 kafelek 32-wierszowy dla M niepodzielnego przez 8 ([T30](#t30-mnożenie-dla-małego-m-kafelek-bm8-batched-gemv-i-rdzeń-small-batch-przed-m5)). [#741](https://github.com/trymirai/uzu/pull/741) dodaje trasy QMV według `DeviceIdentity` (M1…M5 Max, z nazwy urządzenia Metal) i dokładnych (N, K) jednego modelu ([T4](#t4-zunifikowany-gemv-dla-decode-jedno-źródło-dla-wag-pełnej-precyzji-i-kwantyzowanych-oraz-tablice-strojenia)); [#780](https://github.com/trymirai/uzu/pull/780) („Fotfix for running on iPhones”) uczy parser nazw układów A14–A19 Pro oraz M3 i M5 Ultra.
4. Wycofanie: [#779](https://github.com/trymirai/uzu/pull/779) („A proper replacement of the device profile but needs rebenchmarking”) zostawia w kontekście liczbę rdzeni i rodzinę GPU; [#1023](https://github.com/trymirai/uzu/pull/1023) usuwa tablicę batched QMV; [#1061](https://github.com/trymirai/uzu/pull/1061): „Pick the GEMM tile by batch size only, and delete the width and GPU-family checks plus two unused tiles”.

W HEAD `MetalContext` ma `gpu_core_count` i `supports_mxu`. `device_extensions.rs` czyta je przez prywatne selektory `gpuCoreCount` (domyślnie 8) i `supportsMXU` (domyślnie false), po sprawdzeniu `respondsToSelector:`. Z liczby rdzeni korzystają: reguła „No split-K once tiles fill cores” z #1314 ([T33](#t33-split-k-gemm-z-osobnym-kernelem-redukcji-i-podziałem-k-w-threadgroup)), wybór między GEMV a GEMM int8 i szybka ścieżka GEMV W8 przy N ≥ 32 · `gpu_core_count`; flaga MXU wybiera rdzeń GEMM ([T2](#t2-gemm-na-jednostkach-macierzowych-m5-mxu-przez-metal-performance-primitives)).

**Efekt.**

- Commit 6b52bd69 (#529): „e2e: gemma4-e2b-4bit +1.3..2.0% per chip, qwen3.5-4B +6.2%, Llama-3.2-1B bf16 +22.9% (M5 Max); no regressions”; PR: „Added 3.69MB from this branch”.
- PR #742 (przed → po): m1 „K4096 N4096 | 9 | 5.16 ms | 2.22 ms”, m2-pro „K2048 N2048 | 9 | 0.38 ms | 0.32 ms”, ale m2 „K4096 N2048 | 9 | 1.56 ms | 1.80 ms”.
- Usunięcie tablic (#779, #1023, #1061) nie ma pomiaru kosztu; #253, #731, #741 i #780 nie podają liczb szybkości.

**Koszty i ograniczenia.** Tablice per nazwa układu psuły się na nowych urządzeniach (#780 naprawiał uruchamianie na iPhone'ach), zwiększały binarkę i wymagały nowego przebiegu pomiarów na każdym układzie, a #741 stroił tylko pięć układów („other chips use same routing from same family”). Reguły z liczby rdzeni i flag działają wszędzie, ale tracą część zysku per układ; ile, PR nie mierzą. Interpretacja: prywatne selektory mogą zniknąć w nowej wersji systemu, a wtedy każdy układ dostanie wartości domyślne (8 rdzeni, bez MXU).

**Jak przenieść do innych silników.** Strojenie opierać na mierzalnych cechach sprzętu (liczba rdzeni, flagi możliwości) i regułach kształtu, a nie na nazwach układów. Politykę trzymać w czystych funkcjach oddzielonych od sprawdzania legalności, a nadpisanie zmienną środowiskową zostawić tylko do testów.

**Przydatność dla unpolar.** Brak. Tablice uzu stroiły kernele GPU dla decode i małego M; iOS liczy na CPU, a na Macu wybór kerneli należy do backendu Metal llama.cpp. Przenosi się tylko zasada dla karty O06: ścieżkę CPU wybierać według cech procesora odczytanych w czasie działania (np. i8mm, którego według założenia O06 brakuje iPadom z M1), a nie według nazwy urządzenia. llama.cpp robi to już przez warianty backendu, których statyczny XCFramework nie obsłuży ([raport llama.cpp, T19](ggml-org--llama.cpp.md#t19-warianty-backendu-cpu-i-wykrywanie-cech-procesora-w-czasie-działania)).

### T40. Fuzja w RMSNorm: dodanie residuala, kopia shortcut i rotacja Hadamarda

![T40: Fuzja w RMSNorm: dodanie residuala, kopia shortcut i rotacja Hadamarda](trymirai--uzu/t40.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`e6f9e3c48289`](https://github.com/trymirai/uzu/commit/e6f9e3c48289710fac5cff8bfa8057801fbee78e) wprowadzenie: kopia do shortcut w normie, [`57f1cdeb3988`](https://github.com/trymirai/uzu/commit/57f1cdeb39889f2da5def5f11c35382217e89aaa) wprowadzenie: dodanie residuala w normie, [`c6d1c8232a47`](https://github.com/trymirai/uzu/commit/c6d1c8232a47667f94334e8e87ba3aa25debdb55) strojenie: pętla z krokiem bloku i jeden `rsqrt`, [`32655c2db262`](https://github.com/trymirai/uzu/commit/32655c2db26275ca53337b1fbd2285e524299ad3) rozszerzenie: warianty z rotacją Hadamarda, [`71f14a4d2c0a`](https://github.com/trymirai/uzu/commit/71f14a4d2c0a6666f8177e40fabf26ebd7f551c0) RMSNorm i LayerNorm w jednym kernelu, [`ee42368ece2d`](https://github.com/trymirai/uzu/commit/ee42368ece2d73ffe7091bd3e82dfcec0911f095) strojenie: 4 wartości na wątek |
| PR | [#319](https://github.com/trymirai/uzu/pull/319), [#320](https://github.com/trymirai/uzu/pull/320), [#327](https://github.com/trymirai/uzu/pull/327), [#277](https://github.com/trymirai/uzu/pull/277), [#545](https://github.com/trymirai/uzu/pull/545), [#1166](https://github.com/trymirai/uzu/pull/1166) |
| unpolar | **brak**: ggml-cpu w b12110 już fuzuje `RMS_NORM` z `MUL` i nie kopiuje residuala, rotacji unpolar nie ma, a zostaje dodawanie residuala, czyli jedno przejście po 0,26 MB na normę przy `n_ubatch` 64 |

**Problem.** Przed normą warstwa robiła osobne kernele: `TensorCopy` (stan główny do bufora shortcut) na wejściu warstwy i `TensorAddSwap` (dodanie residuala) po attention i po MLP. Każdy to dispatch oraz zapis i odczyt całego stanu, a norma zaraz potem czyta ten sam wiersz.

**Mechanizm.**

1. [#319](https://github.com/trymirai/uzu/pull/319): `copy_to_shortcut` (SPECIALIZE) i opcjonalny bufor shortcut w RMSNorm; kopię robi norma warstwy 0, osobny `TensorCopy` znika.
2. [#320](https://github.com/trymirai/uzu/pull/320): `residual_add`: norma czyta `input + shortcut`, zapisuje sumę z powrotem do shortcut i normalizuje ją. Dodanie po attention trafia do normy przed MLP, a dodanie po MLP do normy przed attention następnej warstwy albo do normy wyjściowej; znikają dwa dispatche `TensorAddSwap` na warstwę. Oba PR są wydzielone z [#277](https://github.com/trymirai/uzu/pull/277), który dodał warianty z rotacją Hadamarda wejścia następnej warstwy liniowej ([T12](#t12-randomized-hadamard-transform-incoherence-processing-z-fuzją-w-normie-embeddingu-i-epilogu-gemm)).
3. [#327](https://github.com/trymirai/uzu/pull/327): zamiast `GRAIN_SIZE = 4` kolejnych elementów na wątek pętla `i += BLOCK_SIZE`, więc sąsiednie wątki czytają sąsiednie elementy; `rsqrt` liczony raz.
4. [#1166](https://github.com/trymirai/uzu/pull/1166): `VALUES_PER_THREAD = 4` z wektorowymi `load_vec4` i `store_vec4`, a rotacja `hadamard::simdgroup_transform_vector` działa na tych 4 wartościach w rejestrach.

W HEAD to jeden kernel `Normalization` (`metal/kernel/normalization/normalization.metal`): threadgroup 1024 wątków na wiersz, opcje `copy_to_shortcut`, `residual_add`, `use_hadamard`, `subtract_mean`, `has_scales`, `has_biases` jako function constants ([T36](#t36-specjalizacja-kerneli-przez-function-constants-w-dsl-kerneli)). Backend CPU i Vulkan mają te same specjalizacje.

**Efekt.**

- PR #327 (`cargo bench` na „macbook”, chip niepodany): „7–65% faster across all configs, scaling with batch×dim (up to ~2.9× at B1024×D4096)”; dla „Batch[1]Dim[1024]” czas „[4.0541 µs 4.1064 µs 4.1512 µs]”, zmiana „[−9.1822% −8.0437% −6.9428%]”.
- PR #1166 (sprzęt niepodany): „Speedup: 1.2–1.9× at small batches, 1.0–1.15× at large”.
- PR #319 i #320 nie podają pomiarów. Ten sam wzór w drafterze Weaver ([T9](#t9-weaver-drzewo-draftów-z-uczonym-re-rankingiem-confidence-head-i-kształtami-drzewa-per-urządzenie)), PR #637: „Residual adds fused into norm shortcut path ... −2 dispatches per block.”

**Koszty i ograniczenia.** Shortcut trzyma nieznormalizowany residual, więc tracing i norma wyjściowa wymagały osobnej obsługi. Inny kod daje inne zaokrąglenia: „different codegen seems to cause 2 BF16 ULPs of difference in the final result which fails under previous eps” (#319). Interpretacja: wektoryzacja wymaga liczby elementów podzielnej przez 4.

**Jak przenieść do innych silników.** Wzorzec grafu to ADD → RMS_NORM → MUL, w którym wynik ADD jest też następnym residualem, więc kernel musi zapisać dwa wyjścia: sumę i znormalizowany wiersz. W ggml-cpu `ggml_can_fuse` wymaga, by każdy węzeł poza ostatnim miał jednego konsumenta; ADD residuala ma dwóch, więc potrzebny jest wyjątek. Metal w llama.cpp ma NORM_MUL_ADD i ADD_CHAIN, ale nie ADD przed normą ([raport llama.cpp, T53](ggml-org--llama.cpp.md#t53-fuzje-operacji-w-backendzie-metal-ssm_conv-z-silu-gdn-z-kopią-stanu-normy-i-łańcuchy-dodawań)); ExLlamaV3 robi to samo co uzu (`rms_norm_res_in`, [raport ExLlamaV3, T31](turboderp-org--exllamav3.md#t31-drobne-fuzje-residual-w-następnej-rmsnorm-rope-z-normą-głowic-i-fuzje-dla-nowych-architektur)).

**Przydatność dla unpolar.** Brak. W b12110 `ggml_compute_forward_rms_norm_mul_fused` już liczy normę z mnożeniem przez wagę w jednym przejściu ([raport llama.cpp, T21](ggml-org--llama.cpp.md#t21-operacje-poza-mnożeniem-macierzy-na-cpu-fuzja-rmsnorm-wektorowy-expf-cache-rope-i-fp16)), graf trzyma residual jako referencję do tensora (nie ma kopii do usunięcia), a rotacji Hadamarda unpolar nie używa. Zostaje dodawanie residuala: w `qwen35` dwa na warstwę, 48 na ubatch. Interpretacja: każde to jedno przejście po 64 × 1 024 × 4 B = 0,26 MB przy `n_ubatch` 64, więc fuzja z normą nie da mierzalnego zysku na element. Bliższy odpowiednik #327 i #1166 to sama suma kwadratów: w b12110 liczy ją skalarna pętla z akumulatorem `double` i komentarzem „worth switching to explicit SIMD?”; warto do niej wrócić tylko, gdy profil per op z karty O12 pokaże normy jako widoczną pozycję.

### T41. Projekcje scalone w jeden GEMM i wycofanie fused MLP

![T41: Projekcje scalone w jeden GEMM i wycofanie fused MLP](trymirai--uzu/t41.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`cc8f1240f438`](https://github.com/trymirai/uzu/commit/cc8f1240f438fd0e48a06d86ac22e6bbcd1195dc) wprowadzenie fused MLP (up projection z aktywacją w epilogu) w merge'u wydania 0.1.7, z commitu `560b31dc3f8c` gałęzi dev, [`daaa4852e4cf`](https://github.com/trymirai/uzu/commit/daaa4852e4cfa024c685742b9ef196b40b8368fc) usunięcie fused MLP, [`702c172ec56a`](https://github.com/trymirai/uzu/commit/702c172ec56a60b584fd8c471fdce86483c02131) jedna projekcja K/V dla wszystkich warstw draftera DFlash, [`5c7d7219a23b`](https://github.com/trymirai/uzu/commit/5c7d7219a23b0ca8d7898ed64bb8990f2d8e6f02) Q, K, V i bramka attention z jednego GEMM (QKVG) |
| PR | brak numeru PR, [#192](https://github.com/trymirai/uzu/pull/192), [#665](https://github.com/trymirai/uzu/pull/665), [#856](https://github.com/trymirai/uzu/pull/856) |
| unpolar | **częściowa**: `qwen35` w b12110 mnoży to samo wejście 4 razy w każdej warstwie GDN i 2 razy w FFN; scalenie nie zmienia wartości wag, ale na iOS BLAS dekwantyzuje do F32 całą największą macierz, więc bufor rośnie o ok. 8,5 MB przy 11,1 MB marginesu |

**Problem.** Kilka projekcji czyta to samo wejście: Q, K, V i bramka wyjścia attention, cztery projekcje wejścia Gated DeltaNet, up i gate w MLP. Osobne mnożenia to osobne dispatche i osobne odczyty aktywacji, a wąskie macierze (np. K i V przy GQA albo beta i alfa GDN z jednym wyjściem na głowę) słabo wypełniają GPU przy małym M.

**Mechanizm.**

1. Scalanie poziome w HEAD: warstwa GDN ma jedno `in_projection` o szerokości `conv_dim + value_dim + num_heads + num_heads`, czyli QKV, Z, beta i alfa w jednym GEMM (`encodable_block/mixer/delta_net.rs`). Gęsty MLP ma jedno `up` o szerokości `2 * hidden_dimension` (up i gate) i osobny kernel `GatedActMul` (`encodable_block/mlp/dense.rs`).
2. [#856](https://github.com/trymirai/uzu/pull/856) (format modelu 0.16.1, z #699 „Execute fused QKVG attention projections”): Q, K, V i bramka wyjścia attention z jednego GEMM. `attention_prepare`, `qkv_norm` i `sigmoid_gate` czytają spakowane wiersze `qkvg` przez `input_row_stride` i `gate_row_stride`, bez kopii.
3. [#665](https://github.com/trymirai/uzu/pull/665): w drafterze [T8](#t8-dflash-blokowy-drafter-i-obcięcie-jego-prefillu-oraz-readoutu) jedna projekcja `state_kv_projection` o szerokości `num_layers · 2 · num_groups · head_dim` zastępuje projekcję K/V każdej warstwy draftera: „Fuse many small GEMMs into one bigger GEMM”. Wynik jest dzielony na warstwy kopiami i dopisywany przez `append_projected_kv`.
4. Wycofane: commit [`560b31dc3f8c`](https://github.com/trymirai/uzu/commit/560b31dc3f8ccf385ab3534ac493d9ecee04f46a) („wip”, bez PR) dodał `kernel/mlp_fused/`, czyli warianty steel GEMM, GEMV i split-K z epilogiem `mlp_epilogue.h`, który liczył aktywację bramki zaraz po up projection, oraz `MlpFusedBlock` i kwantyzowane `MlpFusedQmv/Qmm`. [#192](https://github.com/trymirai/uzu/pull/192) usunął je bez podania powodu. W tym diffie usuwane `mlp_fused_block()` nie ma wywołań, a budowa warstwy używała `mlp_block`. Interpretacja: martwy kod zniknął przed ujednoliceniem kerneli w DSL ([T1](#t1-jeden-kernel-gemm-prolog-wag-rdzeń-mma-i-transformacja-wyjścia)). W HEAD epilog bramki nie wrócił: `GatedActMul` fuzuje za to rotację i kwantyzację wejścia down projection ([T12](#t12-randomized-hadamard-transform-incoherence-processing-z-fuzją-w-normie-embeddingu-i-epilogu-gemm)).

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Wagi muszą leżeć w pliku już sklejone, więc zmiana wymaga nowego formatu modelu (0.16.1 dla QKVG). Konsumenci czytają wiersze ze skokiem zamiast ciągłego tensora. W DFlash podział wyniku dokłada kopie na każdy token. Fuzja z epilogiem mnożyła warianty kerneli (GEMM, GEMV, split-K, kwantyzowane) i została usunięta.

**Jak przenieść do innych silników.** Skleić przy konwersji wagi projekcji czytających to samo wejście, liczyć jeden GEMM i rozdzielać wynik widokami ze skokiem wiersza. llama.cpp robi to dla `qwen35` po b12110 (PR #32102: [QKV | Z] i [beta | alfa], [raport llama.cpp, T48](ggml-org--llama.cpp.md#t48-scalone-projekcje-przy-konwersji-gguf-qkv-z-bramką-i-beta-z-alfa-w-jednym-gemm)); ExLlamaV3 liczy takie projekcje w jednym uruchomieniu bez sklejania wag ([raport ExLlamaV3, T8](turboderp-org--exllamav3.md#t8-multilinear-projekcje-z-tego-samego-wejścia-w-jednym-uruchomieniu)).

**Przydatność dla unpolar.** Częściowa. W b12110 `qwen35.cpp` mnoży znormalizowane wejście warstwy GDN przez `wqkv`, `wqkv_gate`, `ssm_beta` i `ssm_alpha` osobno, FFN przez `ffn_up` i `ffn_gate` osobno, a attention przez Q z bramką, K i V (jedno `attn_qkv` tylko wtedy, gdy GGUF je ma). Razem to 6 mnożeń tego samego wejścia w warstwie GDN i 5 w warstwie attention, a uzu liczy je dwoma (jedno dla mixera, jedno dla MLP). Liczba operacji się nie zmienia; Interpretacja: zysk to mniej węzłów grafu, a na ścieżce int8 CPU (karta O07) jedna konwersja aktywacji do Q8_0 na wejście zamiast jednej na każde `MUL_MAT`. Na iOS przy BLAS-ie bufor roboczy rośnie do największej macierzy w F32 ([raport llama.cpp, T16](ggml-org--llama.cpp.md#t16-backend-blas-wagi-dekwantyzowane-do-f32-i-cblas_sgemm-dla-ubatchy-od-32-tokenów)). Interpretacja z wymiarów z raportu llama.cpp (16 głów, 128): in_proj w stylu uzu ma (6 144 + 2 048 + 16 + 16) × 1 024 × 4 B = 33,7 MB wobec 25,2 MB dla `wqkv`, czyli +8,5 MB przy 11,1 MB marginesu. Kroki:

1. Na MacBooku Air M4 w kopii b12110 (karta O12) przenieść z llama.cpp PR #32102 ładowanie `attn_qkv_gate` i `ssm_beta_alpha`, przekonwertować `basal-omni-pico` i zmierzyć p95 elementu, footprint (limit 730 MB) i odczyty wobec stockowego buildu Metal b12110 w trzech świeżych procesach.
2. Na iPhone Air tylko razem z kartą O07 (bez BLAS-u) albo z BLAS-em w plastrach: zmierzyć pik `phys_footprint`, ms na element i odczyty w granicy 0,01, trzy świeże procesy.
3. Scalenie up i gate w FFN dodać dopiero, gdy krok 1 lub 2 pokaże zysk; wymaga zmiany konwertera i widoków w `qwen35.cpp`.

### T42. Bufory scratch i tablice wag bez zerowania

![T42: Bufory scratch i tablice wag bez zerowania](trymirai--uzu/t42.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`46f237a9340c`](https://github.com/trymirai/uzu/commit/46f237a9340c6bd22b7d250a48186a8fffbf6b6b) wprowadzenie: bufory scratch bez zerowania, [`f4a9f85c28c0`](https://github.com/trymirai/uzu/commit/f4a9f85c28c0f46e9fcbf5625ed19d7f68096cae) rozszerzenie: wagi i plastry KV przy ładowaniu, `create_array_zeros` jako jawna nazwa zerowania |
| PR | [#216](https://github.com/trymirai/uzu/pull/216), [#282](https://github.com/trymirai/uzu/pull/282) |
| unpolar | **częściowa**: w b12110 nie są zerowane wagi (mmap) ani bufor obliczeń, a zerowany stan rekurencyjny i tak jest cały zapisywany; zostają KV cache (12,6 MB, zysk tylko dla krótkich elementów) i metadane grafu, które llama.cpp przestał zerować dopiero po b12110 |

**Problem.** Zerowanie świeżego bufora zapisuje każdą jego stronę. Na Apple każda zapisana strona pamięci anonimowej staje się brudna i liczy się do footprintu procesu, nawet jeśli program nigdy jej potem nie użyje. Przy wagach to także dodatkowe przejście po pamięci, zanim odczyt pliku i tak nadpisze dane.

**Mechanizm.**

1. [#216](https://github.com/trymirai/uzu/pull/216) (opis PR: „Delay page allocation”): `ScratchBuffers` (`forward_pass/scratch_buffers.rs`, jeden bufor o maksymalnym kształcie na każdy pośredni tensor modelu) tworzy bufory przez `context.create_array_uninitialized` zamiast `create_array`, która zerowała.
2. [#282](https://github.com/trymirai/uzu/pull/282): `create_array` dostaje nazwę `create_array_zeros`, więc zerowanie jest widoczne w każdym miejscu wywołania. `parameters/loader.rs` czyta każdy tensor wag do `create_array_uninitialized`, plastry KV w `kv_cache_layer.rs` też nie są zerowane. Ten sam PR czyta `ModelMetadata` z `config.json` raz i przekazuje dalej („Read ModelMetadata from config.json only once”) oraz dodaje test `tests/performance/model_loading_perf_test.rs`.

Później `scratch_buffers.rs` zastąpił alokator ([T16](#t16-alokator-pamięci-gpu-pule-per-command-buffer-aliasowanie-po-czasie-życia-i-śledzenie-zależności-zakresów)), a KV cache przeszedł na rzadkie bufory, w których niezmapowana strona w ogóle nie istnieje fizycznie ([T17](#t17-rzadkie-bufory-kv-cache-rezerwacja-całego-kontekstu-i-mapowanie-stron-256-kib-na-żądanie)).

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Zawartość bufora jest nieokreślona, więc kernel, który czyta dopełnienie przed zapisem (np. brzeg kafelka albo wiersze cache poza zapisanymi), wymaga jawnej inicjalizacji. Interpretacja: odroczone strony przesuwają koszt przydziału strony na pierwszy zapis w kernelu, więc pik pamięci maleje tylko wtedy, gdy część bufora zostaje nieużyta.

**Jak przenieść do innych silników.** Przejrzeć bufory zerowane przy tworzeniu i usunąć zerowanie tam, gdzie zawartość jest nadpisywana przed odczytem albo system i tak daje strony zerowe (świeża pamięć z `mmap` lub `vm_allocate`). Zerowanie zostawić tam, gdzie kernel czyta dopełnienie, i nazwać je jawnie.

**Przydatność dla unpolar.** Częściowa. Przegląd b12110 w buildzie CPU na iOS: wagi są zmapowane z pliku (czyste strony, poza `phys_footprint`). Bufor obliczeń (9,9 MB) przydziela `ggml_backend_cpu_buffer_type_alloc_buffer` przez `ggml_aligned_malloc` (`vm_allocate`) bez `memset`. Stan rekurencyjny (40,4 MB) i KV cache (12,6 MB) zeruje `llama_memory_bufs::emplace` (`ggml_backend_buffer_clear(buf, 0)`, czyli `memset`). Metadane grafu zeruje `std::vector::resize` w `llm_graph_result` (`buf_compute_meta`). Interpretacja: przy elemencie z pytaniem zapisywane są oba wiersze stanu rekurencyjnego (stan elementu i kopia dla pytania), więc jego zerowanie piku nie podnosi. KV cache daje zysk tylko krótszym elementom ([T17](#t17-rzadkie-bufory-kv-cache-rezerwacja-całego-kontekstu-i-mapowanie-stron-256-kib-na-żądanie)). Metadane grafu przestał zerować sam llama.cpp w [#32043](https://github.com/ggml-org/llama.cpp/pull/32043) po b12110 ([raport llama.cpp, T11](ggml-org--llama.cpp.md#t11-rezydentna-pamięć-hosta-vm_allocate-na-apple-i-metadane-grafu-bez-zerowania)), co jest kandydatem do pozycji „allocator 10,0 MB”. Kroki:

1. W kopii b12110 (karta O12) przenieść zmianę z llama.cpp #32043 (`new uint8_t[meta_size]` zamiast `std::vector::resize`) i pominąć `memset` bufora KV dla świeżego `vm_allocate` (kroki w [T17](#t17-rzadkie-bufory-kv-cache-rezerwacja-całego-kontekstu-i-mapowanie-stron-256-kib-na-żądanie)).
2. Na iPhone Air zmierzyć trzy świeże procesy dla elementu ze stanem 256 tokenów i dla najdłuższego (957 tokenów): pik `phys_footprint`, ms na element. Odczyty powinny być identyczne ze stockowym b12110 (limit 0,01), bo żadna wartość się nie zmienia: strony `vm_allocate` są zerowe, a metadane są zapisywane przed użyciem.
3. Odzyskany margines dla najdłuższego elementu przeznaczyć na `n_ubatch` 128 (karta O10).

### T43. Geometria dispatchy elementwise i usuwanie drobnych dispatchy

![T43: Geometria dispatchy elementwise i usuwanie drobnych dispatchy](trymirai--uzu/t43.svg)

| | |
| --- | --- |
| Kategoria | `kernels` |
| Commity | [`d7e5dbf542c6`](https://github.com/trymirai/uzu/commit/d7e5dbf542c611e3e298ebb300b080f1df214872) strojenie: 256 wątków w `TensorAddSwap` i `TensorCopy`, [`86b635cfe8f0`](https://github.com/trymirai/uzu/commit/86b635cfe8f069560bc0accff79422f8f68ab240) strojenie: RoPE i ShortConv, [`14163e07516c`](https://github.com/trymirai/uzu/commit/14163e07516c8aff10ca42ac2b817fe82b4d580d) usunięcie wypełniania zerami w weryfikacji drzewa GDN, [`8b5aed4bf99b`](https://github.com/trymirai/uzu/commit/8b5aed4bf99bd3082c31f2ae305cc73ae842182b) kontekst: kopie i wypełnienia jako kernele compute, [`112c12356a82`](https://github.com/trymirai/uzu/commit/112c12356a82cc5ec6c3b5075f87f979ae0f59cd) usunięcie kopii wejścia projekcji w warstwie konwolucyjnej |
| PR | [#280](https://github.com/trymirai/uzu/pull/280), [#304](https://github.com/trymirai/uzu/pull/304), [#926](https://github.com/trymirai/uzu/pull/926), [#934](https://github.com/trymirai/uzu/pull/934), [#1359](https://github.com/trymirai/uzu/pull/1359) |
| unpolar | **brak**: to strojenie wymiarów threadgroup i liczby dispatchy w kernelach Metal, mierzone na krokach decode; iOS liczy na CPU, a backend Metal w llama.cpp ma własne kernele elementwise |

**Problem.** Kernele elementwise (kopia, dodanie residuala, RoPE, krótka konwolucja) wykonują mało pracy na wątek. Ich koszt zależy od geometrii dispatcha: ile wątków ma threadgroup i który indeks wątku biegnie po ciągłej pamięci. Przy decode i weryfikacji drafta każdy dodatkowy dispatch (kopia, wypełnienie zerami) dokłada stały narzut do kroku.

**Mechanizm.**

1. [#280](https://github.com/trymirai/uzu/pull/280): `TensorAddSwap` i `TensorCopy` z `AXIS(length, 32)` na `AXIS(length, 256)`, czyli 256 wątków w threadgroup zamiast 32. Ten sam PR zmienia też GEMV (`QmvFast` z 2 na 8 simdgroups) i dodaje kafelek `QmmTransposedWide` ([T4](#t4-zunifikowany-gemv-dla-decode-jedno-źródło-dla-wag-pełnej-precyzji-i-kwantyzowanych-oraz-tablice-strojenia)).
2. [#304](https://github.com/trymirai/uzu/pull/304) (wydzielony z #277): RoPE `AXIS(head_dim, 128)` zamiast 32. W kernelach ShortConv (`ShortConvPrefill`, `ShortConvDecode`) threadgroup zmienia kształt z 32 tokenów × 1 kanał na 1 token × 256 kanałów, a `ShortConvPack` i `ShortConvTrie` mają 256 zamiast 32 wątków po kanałach. Kernele ShortConv adresują bufor jako wiersz × `model_dim` + kanał (np. `padded_row * model_dim + channel_idx` w `ShortConvPrefill`), więc po zmianie sąsiednie wątki czytają sąsiednie adresy zamiast adresów odległych o `model_dim`. Interpretacja: to łączy dostępy wątków simdgroup w ciągłe odczyty.
3. [#926](https://github.com/trymirai/uzu/pull/926): kernele weryfikacji drzewa GDN ([T23](#t23-stan-rekurencyjny-w-drzewie-draftów-weryfikacja-gdn-z-maską-przodków-stateadvance-i-shortconv)) nie dostają już bufora `h0_indices`; stan początkowy partii jest zawsze pod indeksem partii („always read from 0”), więc znika polecenie wypełnienia zerami na GPU.
4. [#1359](https://github.com/trymirai/uzu/pull/1359), punkt 2: projekcja kernela w warstwie konwolucyjnej (`TransformerLayerConv`) czyta wejście w miejscu (`InputAccess::Preserve`) zamiast je najpierw kopiować, „removing one blit per conv layer”.
5. Stan HEAD: nie ma już plików `tensor_copy`, `tensor_add_swap` ani `rope/rope.metal`. Obrót RoPE to funkcja `rope_rotate` w `kernel/attention/rope.h`, a kopie i wypełnienia robią kernele compute `BlitCopy` i `BlitFill` (`kernel/blit.metal`): 16 bajtów (`uint4`) na wątek, 256 wątków, wyrównanie jako `SPECIALIZE`. Powstały w [#934](https://github.com/trymirai/uzu/pull/934) jako obejście błędu profilera („Some weird blit-compute interaction crashes metal profiler”), a nie dla szybkości.

**Efekt.**

- PR #280 (generowanie / prefill, sprzęt niepodany): „LFM2-1.2B | +10.5% | +26.3%”, „Qwen3-0.6B | +2.4% | +2.9%”, „Qwen3-4B-MLX-8bit | +17.8% | +10.8%”. Tabela obejmuje trzy zmiany naraz, więc udziału 256 wątków nie da się wydzielić.
- PR #926: „Save ~ 0.7 us”.
- PR #1359 (ms na krok przy kroku 14,04 ms): „W2 no split-K + conv no copy | Drops 30 draft dispatches | −0.08 | 0.6 %”, razem ze zmianą split-K dla wag 2-bitowych.
- PR #304 nie podaje liczb.

**Koszty i ograniczenia.** Wymiary threadgroup są wpisane ręcznie w każdym kernelu, bez zależności od urządzenia. Czytanie wejścia w miejscu wymaga, żeby nic nie nadpisało bufora przed projekcją; to gwarantuje kolejność w kodzie warstwy, a nie mechanizm ogólny.

**Jak przenieść do innych silników.** Dla kerneli elementwise: threadgroup 256 wątków, najszybciej zmieniający się indeks wątku po wymiarze ciągłym w pamięci (kanały), 16 bajtów na wątek. Kopie i wypełnienia zerami warto usuwać przez odczyt w miejscu albo indeksowanie, bo przy krokach rzędu kilkunastu ms każdy taki dispatch to ułamki procenta, które się sumują.

**Przydatność dla unpolar.** Brak. Wszystkie zmiany dotyczą kerneli Metal, a pomiary pochodzą z kroków decode i weryfikacji drafta, których unpolar nie wykonuje. Na iOS unpolar liczy tylko na CPU. Na Macu llama.cpp ma własne kernele elementwise i fuzje, m.in. SSM_CONV z SiLU ([raport llama.cpp, T53](ggml-org--llama.cpp.md#t53-fuzje-operacji-w-backendzie-metal-ssm_conv-z-silu-gdn-z-kopią-stanu-normy-i-łańcuchy-dodawań)). Interpretacja: odpowiednik na CPU, czyli usuwanie kopii z grafu `qwen35`, trzeba by znaleźć w samym grafie llama.cpp; uzu nie daje do tego ani mechanizmu, ani pomiaru.

### T44. Aktywne odpytywanie zakończenia pracy Metal zamiast blokującego oczekiwania

![T44: Aktywne odpytywanie zakończenia pracy Metal zamiast blokującego oczekiwania](trymirai--uzu/t44.svg)

| | |
| --- | --- |
| Kategoria | `cpu-overhead` |
| Commity | [`5baa58b71dfb`](https://github.com/trymirai/uzu/commit/5baa58b71dfbf7ec125841a02972d54f1bb821a8) przygotowanie: `wait_until_completed` jako `async fn` na kanale futures, [`63d10a6a95f7`](https://github.com/trymirai/uzu/commit/63d10a6a95f72c9339332c0b60366ad44f07c733) wprowadzenie: odpytywanie co 20 µs przez 50 ms |
| PR | [#975](https://github.com/trymirai/uzu/pull/975), [#1098](https://github.com/trymirai/uzu/pull/1098) |
| unpolar | **brak**: zysk PR #1098 to 16 µs na oczekiwanie na command buffer Metal, a unpolar czeka na GPU kilka razy na element trwający setki milisekund i tylko na Macu |

**Problem.** Po wysłaniu command buffera CPU czeka na wiadomość od handlera commit feedback Metal 4 (MTL4), wysyłaną przez kanał. Blokujące `recv().await` usypia wątek, a jego wybudzenie po przyjściu wiadomości dokłada opóźnienie do każdego kroku. Najbardziej boli to tam, gdzie CPU musi odczytać wynik każdego przebiegu przed zakodowaniem następnego, np. w decode spekulacyjnym, w którym liczba zaakceptowanych tokenów decyduje o kolejnym drzewie.

**Mechanizm.**

1. #975 (dla WebGPU) zamienił `wait_until_completed` na `async fn`, która czeka na kanale futures (`recv().await`) zamiast blokującego `recv()`.
2. #1098 (`backends/metal/command_buffer.rs`, `MetalCommandBufferPending::wait_until_completed`): pętla `try_recv()`, a między próbami `std::thread::sleep(Duration::from_micros(20))`. Po 50 ms od początku czekania pętla przechodzi na zwykłe `recv().await`. Opis PR: „Check feedback every 20 µs for up to 50 ms, then await normally.” Kod jest bez zmian w HEAD i dotyczy każdego oczekiwania na command buffer: prefillu, decode i weryfikacji.

To nie jest czysty spin: wątek śpi po 20 µs między próbami, więc nie zajmuje rdzenia w 100%, ale budzi się sam zamiast czekać na wybudzenie przez nadawcę. Na Vulkanie podobny problem rozwiązuje osobny commit, w którym wątek zakończeń czeka na każdą paczkę po kolei ([T59](#t59-runtime-vulkan-polityka-pamięci-pipeline-cache-timeline-semaphore-i-dzielenie-pracy-pod-watchdog)).

**Efekt.**

- PR #1098 (M4, „qwen3.5-9B-M4 specdec”): „Time per forward: 1.77% lower.”, „Average completion wait: 181 → 165 µs”, „CPU time per token: ~10% higher”.

**Koszty i ograniczenia.** O ok. 10% więcej czasu CPU na token (PR #1098), czyli więcej energii na urządzeniu na baterii; pobór mocy nie był mierzony. Interpretacja: w najgorszym razie wątek budzi się do 2 500 razy na jedno oczekiwanie (50 ms / 20 µs). `std::thread::sleep` wewnątrz `async fn` blokuje na ten czas wątek executora. Zysk jest stały na oczekiwanie, więc liczy się tylko przy krótkich przebiegach.

**Jak przenieść do innych silników.** Hybrydowe czekanie: krótkie odpytywanie z małymi przerwami, a po limicie zwykłe blokujące oczekiwanie. Ma sens, gdy CPU odczytuje wynik każdego kroku, a krok GPU trwa setki mikrosekund do kilku milisekund. llama.cpp ma ten sam schemat po stronie CPU: pracownicy puli wątków ggml odpytują (domyślnie `poll` 50), a potem śpią na zmiennej warunkowej ([raport llama.cpp, T17](ggml-org--llama.cpp.md#t17-pula-wątków-cpu-openmp-albo-trwały-threadpool-ggml-hybrydowe-odpytywanie-bariery-i-pauza)).

**Przydatność dla unpolar.** Brak. Odpytywanie dotyczy tylko oczekiwania na GPU, a iOS w unpolar liczy wyłącznie na CPU. Na Macu element to prefill stanu i prefill pytania, czyli kilka oczekiwań na GPU, a cały element trwa setki milisekund (iPhone 1 339 ms, Mac ok. 1,65 raza szybciej). Interpretacja: przy 16 µs na oczekiwanie zysk to setne części procenta czasu elementu, poniżej szumu pomiaru. Odpowiednik na CPU, czyli odpytywanie i pauza puli wątków ggml, to karta O05 opisana w raporcie llama.cpp; ta technika nic do niej nie dodaje.

### T45. Maska attention liczona w kernelu: causal, sliding window i maska przedziałowa

![T45: Maska attention liczona w kernelu: causal, sliding window i maska przedziałowa](trymirai--uzu/t45.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`4f1a4a78781e`](https://github.com/trymirai/uzu/commit/4f1a4a78781e57aa85b4f2dfe03e13d56755f34f) wprowadzenie: usunięcie bufora maski i `should_use_key`, [`72286062d735`](https://github.com/trymirai/uzu/commit/72286062d7356a69e14d9513f44d38c38bb160f6) osobny dispatch bez maski dla podziałów w pełni widocznych, [`29b69adbcb53`](https://github.com/trymirai/uzu/commit/29b69adbcb53a52b100d290f9e2cbedf963c24a6) maska przedziałowa, przejście po widocznych blokach i trasa bez podziału (MXU), [`6ab3f5718fb5`](https://github.com/trymirai/uzu/commit/6ab3f5718fb54d7d17da029d0eff115aad5c8d2c) to samo przed M5 |
| PR | [#284](https://github.com/trymirai/uzu/pull/284), [#943](https://github.com/trymirai/uzu/pull/943), [#1249](https://github.com/trymirai/uzu/pull/1249), [#1263](https://github.com/trymirai/uzu/pull/1263) |
| unpolar | **brak**: w b12110 maska to jeden tensor F16 na ubatch dla 6 warstw attention (najwyżej ok. 0,13 MB przy `n_ubatch` 64), który koduje też przynależność komórek do sekwencji po `seq_cp`; `qwen35` nie ma sliding window |

**Problem.** Do końca marca 2026 attention w uzu czytała maskę z bufora float (`fmask`, wymiary zapytania × klucze), który kernel `mask_update` przepisywał przy każdym kroku. Bufor rośnie z długością kontekstu, a każdy wynik QKᵀ wymaga dodatkowego odczytu z pamięci, choć widoczność klucza wynika z kilku liczb: pozycji, offsetu ring buffera, okna i drzewa draftów.

**Mechanizm.**

1. [#284](https://github.com/trymirai/uzu/pull/284): usunięte `mask_update` (Metal i CPU), `fmask` i argumenty `mask_*_stride`. Funkcja `should_use_key(...)` (`mask.metal`, potem `mask.h`; na CPU `cpu/kernel/attention/mask.rs`) liczy widoczność klucza z `RingParams` (offset i długość ring buffera KV), pozycji causal, drzewa (`trie_start..trie_end` i `height`) i okna. Każdy rodzaj maski to osobna specjalizacja function constant (`is_kv_cache_ring`, `is_causal`, `is_trie`, `is_sliding_window`, [T36](#t36-specjalizacja-kerneli-przez-function-constants-w-dsl-kerneli)), więc kernel bez danej maski nie ma jej kodu.
2. Drzewo draftów: węzły są numerowane w porządku DFS, więc klucz j jest przodkiem zapytania i wtedy, gdy `trie_start[j] <= i <= trie_end[j]` ([T7](#t7-weryfikacja-drzewa-draftów-w-jednym-przebiegu-modelu-docelowego)).
3. [#943](https://github.com/trymirai/uzu/pull/943) („Split-major partials so the mask-free and tail dispatches need no barrier”): w HEAD dla zwykłej maski causal na MXU podziały KV leżące w całości przed sufiksem (`q_off`) liczy wariant `mask_free`, a resztę wariant z maską.
4. [#1249](https://github.com/trymirai/uzu/pull/1249) (MXU) i [#1263](https://github.com/trymirai/uzu/pull/1263) (przed M5): „Interval mask: replaced `should_use_key` with one unsigned compare”. `KeyWindow::sees` w `mask.h` to `key_position - oldest_visible < span`, gdzie `span = behind + ahead + 1` (causal: `ahead = 0`, okno nieprzyczynowe symetryczne). Brak okna to szerokość `INVALID_POSITION` (0x7FFFFFFF), więc to samo porównanie daje maskę causal, a klucze poza końcem mają pozycję `INVALID_POSITION`. „Visible-key walk”: `VisibleKeyBlocks` wylicza tylko bloki w oknie, z zawinięciem ring buffera, a podziały KV dzielą tylko te bloki ([T26](#t26-polityka-split-kv-i-rozmiaru-kafelków-attention-według-zajętości-gpu)). „Add no-split and make it the normal route”: bez podziału kernel macierzowy pisze wyjście sam (`store_output_row`).

**Efekt.**

- PR #1249 (MXU według tytułu, sprzęt nienazwany): „Add no-split and make it the normal route (sliding prefill, 7–13 % faster)”, „Visible-key walk: splits cover only visible blocks (sliding decode, ~10% faster)”.
- #284, #943 i #1263 nie podają pomiarów.

**Koszty i ograniczenia.** Widoczność musi dać się opisać pozycją i przedziałem: jedna sekwencja na KV cache, ring, okno, drzewo DFS. Maska dowolna, np. kilka sekwencji przeplecionych w jednym cache, się nie mieści. Każdy rodzaj maski mnoży warianty pipeline'ów.

**Jak przenieść do innych silników.** Maskę liczyć w kernelu z pozycji klucza i zapytania, okno i causal zapisać jako jedno porównanie bez znaku, drzewo jako przedział DFS, a przy sliding window przechodzić tylko po blokach w oknie. Podziały KV w pełni widoczne liczyć wariantem bez maski.

**Przydatność dla unpolar.** Brak. W b12110 maska KQ to jeden tensor F16 `n_kv × n_tokens` na ubatch, wypełniany na hoście (`llama_kv_cache::set_input_attn_mask`) i wspólny dla 6 warstw attention; `n_kv` jest wyrównane do 256 i nie przekracza `n_ctx`. Interpretacja: na iOS to najwyżej 1 024 × 64 × 2 B = 131 072 B przy `n_ubatch` 64. Maska koduje też, które komórki należą do sekwencji pytania po `llama_memory_seq_cp` ([raport llama.cpp, T34](ggml-org--llama.cpp.md#t34-api-batch-i-komórki-kv-z-seq_id-parallel-decoding-na-wspólnym-cache-z-maską-kq)), czego porównanie pozycji nie zastąpi bez zmiany układu komórek. Kafelkowy FA na CPU już pomija w pełni zamaskowane kafle ([raport llama.cpp, T33](ggml-org--llama.cpp.md#t33-flashattention-jako-op-ggml-i-jego-implementacja-na-cpu-online-softmax-kafelki-i-podział-kv)), a `qwen35` ma globalną attention, więc przejście po oknie nie ma zastosowania.

### T46. KV cache sliding window jako bufor pierścieniowy o rozmiarze okna

![T46: KV cache sliding window jako bufor pierścieniowy o rozmiarze okna](trymirai--uzu/t46.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`dfb71dc5287e`](https://github.com/trymirai/uzu/commit/dfb71dc5287ec990b274065a29b1ecc0be541b06) przebudowa: pierścień `window_length` slotów i maska o szerokości okna, [`2991720d2258`](https://github.com/trymirai/uzu/commit/2991720d2258c9b3317d0482a1c988d531b881af) poprawka: najnowszy slot przy krótkich promptach, [`74fa465a4439`](https://github.com/trymirai/uzu/commit/74fa465a4439752be90e5c1e3fe74491cc5ca1ad) rozszerzenie na attention non-causal, [`1f190fb8c409`](https://github.com/trymirai/uzu/commit/1f190fb8c4099ff526127986d0b75ea400d17174) poprawka: pomijanie martwych kopii |
| PR | [#38](https://github.com/trymirai/uzu/pull/38), brak numeru PR, [#761](https://github.com/trymirai/uzu/pull/761), [#775](https://github.com/trymirai/uzu/pull/775) |
| unpolar | **brak**: `qwen35` nie ma warstw z oknem przesuwnym, a jego 6 warstw attention patrzy na cały kontekst |

**Problem.** Warstwa sliding window (np. lokalne warstwy Gemmy) patrzy tylko na ostatnie `window_length` tokenów. Gdy ma KV cache i maskę na cały kontekst, trzyma i skanuje wiersze, których maska nigdy nie pokaże.

**Mechanizm.**

1. [#38](https://github.com/trymirai/uzu/pull/38) (`backends/metal/forward_pass/{kv_cache.rs,state.rs}`): warstwa z oknem trzyma `prefix_token_positions` jako stały pierścień `window_length` slotów (na start `INVALID_POSITION`), a akceptacja pisze do slotu `(ring_offset + ring_length + i) % window_length`. Bias attention (maska) ma kształt `[suffix, suffix + window_size]` zamiast `[suffix, suffix + max_prefix_length]` dla każdej warstwy. Ten sam PR usunął synchronizację KV przez shared event („removed event, kept sync only for prefill chunks”).
2. `2991720d2258` poprawił indeks najnowszego slotu, gdy pierścień nie jest jeszcze pełny.
3. [#761](https://github.com/trymirai/uzu/pull/761): wcześniej pierścień dostawały tylko warstwy causal (`is_kv_cache_ring = is_causal && sliding_window_size.is_some()`). Teraz `ring_capacity = sliding_window_size` także dla non-causal, a wszystkie rdzenie attention dostają `KVCacheView { prefix_len, ring: Option<RingParams> }`. Opis commita: „Avoid scanning the full KV cache for DFlash noncausal sliding-window attention.” ([T8](#t8-dflash-blokowy-drafter-i-obcięcie-jego-prefillu-oraz-readoutu)).
4. [#775](https://github.com/trymirai/uzu/pull/775): `KVCacheState::accept` pomija kopię, której cel nadpisze późniejsza kopia z tej samej akceptacji, bo „emitting it would alias in a single kernel dispatch” ([T25](#t25-kernel-kopiowania-zaakceptowanych-wierszy-kv-wariant-tylko-dla-kluczy-i-odczyty-przed-zapisami)).

W HEAD (`mixer/attention/state.rs`) warstwa z pierścieniem ma `ring_capacity + ATTENTION_SUFFIX_CAPACITY` wierszy KV, `ring_params()` liczy `ring_offset = (context_length - ring_length) % capacity`, a reguła martwych kopii zostaje. Maskę okna liczy kernel ([T45](#t45-maska-attention-liczona-w-kernelu-causal-sliding-window-i-maska-przedziałowa)).

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Kernele muszą adresować modulo pojemność, a CPU prowadzi pozycje slotów. Pierścień wymagał kilku poprawek poprawności (`2991720d2258`, #775). Do każdego pierścienia dochodzi obszar sufiksu na 4096 wierszy. Interpretacja: pamięć KV i maska warstwy z oknem rosną z oknem, nie z kontekstem, a koszt attention tej warstwy przestaje rosnąć z długością kontekstu.

**Jak przenieść do innych silników.** Dla warstw z oknem: pierścień o rozmiarze okna plus miejsce na bieżący sufiks, pozycja zapisana przy każdym slocie, maska liczona z pozycji, a kopie nadpisane w tej samej partii pominięte. Pełne warstwy tego samego modelu zostają z cache na cały kontekst.

**Przydatność dla unpolar.** Brak. `qwen35` nie ustawia okna, więc w b12110 `swa_type` zostaje `LLAMA_SWA_TYPE_NONE` i model dostaje zwykłe `llama_memory_hybrid` bez cache SWA ([raport llama.cpp, T38](ggml-org--llama.cpp.md#t38-cache-okna-przesuwnego-swa-i-iswa)). Jego 6 warstw attention potrzebuje całego kontekstu, a warstwy Gated DeltaNet mają stały stan bez KV. Dla modeli z oknem llama.cpp ma już własny cache iSWA.

### T47. Bramka sigmoid wyjścia attention w epilogu kernela

![T47: Bramka sigmoid wyjścia attention w epilogu kernela](trymirai--uzu/t47.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`e80807a20ee0`](https://github.com/trymirai/uzu/commit/e80807a20ee09a1e24bb6cdfdd84fc8cc4cf9659) punkt wyjścia: gated attention z osobnym kernelem `SigmoidGate`, [`f9d747746e8a`](https://github.com/trymirai/uzu/commit/f9d747746e8a59e95d05b8596f526866f2ce30aa) wprowadzenie: bramka w końcowym zapisie attention, [`29b69adbcb53`](https://github.com/trymirai/uzu/commit/29b69adbcb53a52b100d290f9e2cbedf963c24a6) rozszerzenie: bramka w `store_output_row` na trasie bez podziału |
| PR | [#278](https://github.com/trymirai/uzu/pull/278), [#930](https://github.com/trymirai/uzu/pull/930), [#1249](https://github.com/trymirai/uzu/pull/1249) |
| unpolar | **częściowa**: `qwen35` w b12110 liczy bramkę 6 warstw attention trzema osobnymi opami (`ggml_cont_2d`, `ggml_sigmoid`, `ggml_mul`) na CPU iPhone'a, ale to praca elementwise, której udziału w 1 339 ms nikt nie zmierzył, a fuzja wymaga patcha llama.cpp |

**Problem.** Gated attention (Qwen3-Next, Qwen3.5) mnoży wyjście attention element po elemencie przez `sigmoid(g)`, gdzie `g` pochodzi z tej samej projekcji co Q. Osobny kernel czyta wyjście attention i bramkę, a potem zapisuje wynik: jeden dispatch i jedno przejście przez pamięć więcej w każdej warstwie attention na każdym kroku. W weryfikacji speculative decoding kroków jest dużo, a każdy jest krótki.

**Mechanizm.**

1. [#278](https://github.com/trymirai/uzu/pull/278): obsługa gated attention (`has_gate` w `AttentionConfig`) z nowym kernelem: „New SigmoidGate kernel (CPU + Metal) applies element-wise output *= sigmoid(gate) to attention output”, uruchamianym przed `out_projection`.
2. [#930](https://github.com/trymirai/uzu/pull/930): `attention_apply_gate` (`attention_gate.h`) liczy `1 / (1 + exp(-gate))` w float i mnoży wynik przy końcowym zapisie pass 2 kernela two-pass i kernela combine grupowanej attention. Bramka jest specjalizacją function constant (`has_gate`) i czyta wiersze projekcji z krokiem `gate_row_stride`. Osobny `SigmoidGate` działał tylko wtedy, gdy wybrana ścieżka bramki nie nałożyła.
3. [#1249](https://github.com/trymirai/uzu/pull/1249): przy trasie bez podziału kernel macierzowy pisze wyjście przez `store_output_row` (`rotated_output.h`: „Sink, single divide, inverse Hadamard + sign, gate, store.”), więc bramka trafia też do kernela, który nie ma etapu combine.

W HEAD bramka jest argumentem `AttentionMatrix` (bez podziału), `AttentionMatrixCombine` (z podziałem) i `AttentionVector`, a także referencji CPU (`cpu/kernel/attention/compute.rs`). Blok attention (`encodable_block/mixer/attention/mod.rs`) podaje `gate_row_stride` równy szerokości wiersza wspólnej projekcji, bo Q, K, V i bramka wychodzą z jednego GEMM ([T41](#t41-projekcje-scalone-w-jeden-gemm-i-wycofanie-fused-mlp)); osobnego kernela bramki w bloku nie ma.

**Efekt.**

- PR #930 (sprzęt i model nienazwane): „Saves ~0.4ms per verify”.

**Koszty i ograniczenia.** Kernel attention musi znać układ projekcji (krok wiersza bramki) i dostaje po jednym wariancie z bramką i bez. Przy podziale KV bramka działa dopiero w combine, więc każdy kernel końcowego zapisu musi ją obsłużyć. Zysk to jeden dispatch i jeden zapis oraz odczyt wyjścia na warstwę; przy długim prefillu jego udział maleje.

**Jak przenieść do innych silników.** W epilogu kernela FlashAttention, po podzieleniu przez sumę softmaxu, pomnożyć wiersz wyjścia przez `sigmoid` bramki czytanej z wyjścia projekcji z krokiem wiersza. Znika wtedy też kopia bramki do ciągłego bufora.

**Przydatność dla unpolar.** Częściowa. W b12110 `qwen35.cpp` bierze bramkę jako widok `Qcur_full`, kopiuje ją `ggml_cont_2d` (węzeł `gate_reshaped`), liczy `ggml_sigmoid` (`gate_sigmoid`) i mnoży wyjście FA przez `ggml_mul` (`attn_gated`) w każdej z 6 warstw attention, na CPU (iOS) i Metalu (Mac). Interpretacja: przy 957 tokenach i `n_ubatch` 64 to 15 ubatchy × 6 warstw × 3 węzły = 270 dodatkowych węzłów grafu na prefill stanu, każdy elementwise na `n_tokens` × (głowy × wymiar głowy) floatach i każdy z barierą wątków na CPU. To mało przy projekcjach, ale na ścieżce, która liczy się na iPhonie. Liczba 0,4 ms z #930 dotyczy weryfikacji na GPU i nie przenosi się. Kroki:

1. Na iPhone Air zmierzyć w profilu per op łączny czas węzłów `gate_reshaped`, `gate_sigmoid` i `attn_gated` na element (prefill stanu i pytanie).
2. Tylko jeśli przekracza 1% czasu elementu (próg roboczy): w kopii b12110 (karta O12) dodać do `ggml_flash_attn_ext` opcjonalny tensor bramki czytany z krokiem wiersza i nakładać `sigmoid` przy zapisie wyjścia na CPU (`ggml_compute_forward_flash_attn_ext_tiled` i `..._one_chunk`), co usuwa też `ggml_cont_2d`. Zmierzyć trzy świeże procesy: ms na element, pik `phys_footprint` i odczyty w granicy 0,01 od stockowego b12110.

### T48. Współdzielony KV cache między warstwami i sama projekcja Q w warstwach, które go czytają

![T48: Współdzielony KV cache między warstwami i sama projekcja Q w warstwach, które go czytają](trymirai--uzu/t48.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`153837f0ef99`](https://github.com/trymirai/uzu/commit/153837f0ef99cc71471da984e0b9686f2f129761) wprowadzenie: KV cache tylko dla warstw źródłowych, [`44f8a55c214e`](https://github.com/trymirai/uzu/commit/44f8a55c214e86ae9863e739d401b2fe43d14092) rozszerzenie: warstwy czytające cudzy KV liczą tylko Q, [`adb97643730e`](https://github.com/trymirai/uzu/commit/adb97643730ef22c1dd76b2fc8126390f5b9b3a5) refaktor trybów Q/KV, bez zmiany wydajności |
| PR | [#428](https://github.com/trymirai/uzu/pull/428), [#482](https://github.com/trymirai/uzu/pull/482), [#582](https://github.com/trymirai/uzu/pull/582) |
| unpolar | **brak**: `qwen35` nie dzieli KV między warstwami: każda z 6 warstw attention ma własne K i V w 12,6 MB KV cache, a model jest trenowany bez tego podziału |

**Problem.** Modele trenowane ze współdzieleniem KV między warstwami (w uzu: „Gemma4-style sharing”) mają warstwy, które nie tworzą własnych kluczy i wartości, tylko czytają K/V wcześniejszej warstwy. Silnik, który i tak trzyma dla nich KV cache i liczy pełną projekcję QKV, marnuje pamięć, zapisy do cache i obliczenia.

**Mechanizm.**

1. [#428](https://github.com/trymirai/uzu/pull/428): pole `kv_source_layer` w konfiguracji warstwy; `CacheLayers` trzyma wpisy tylko dla warstw-właścicieli i powiązanie dla każdej warstwy, a `cache_for_layer` zwraca `LayerCacheAccess::Owned` albo `Shared { source }`. PR: „Allocates KV cache only for source/owner layers; shared layers reuse the source layer’s keys and values.” oraz „Shared attention layers read from the source cache and skip KV cache updates.”
2. [#482](https://github.com/trymirai/uzu/pull/482): warstwa z `kv_source_layer_index` ma `qkv_output_dim = q_dim` zamiast `q_dim + 2 * kv_dim`, bez normy kluczy i wartości, a `Decoder` buduje drugi `Rope` obracający tylko zapytania, i to tylko wtedy, gdy jakaś warstwa dzieli KV. PR: „KV-sharing layers now project queries only, skipping the K/V projection, key RoPE, and K/V norm they previously computed and discarded”.
3. [#582](https://github.com/trymirai/uzu/pull/582): jawny tryb query-only dla pożyczonego cache i osobne prymitywy Q/KV dla DFlash; według notatek bez wpływu na wydajność.

W HEAD harmonogram cache w `encodable_block/transformer.rs` przypisuje warstwie `StepState::Owned` albo `StepState::Shared(...)` według `kv_source_layer_index`, a blok attention (`encodable_block/mixer/attention/mod.rs`) przy `is_kv_sharing` nie ma głów KV ani norm K/V. Rzadka attention ([T49](#t49-qsa-rzadka-attention-blokowa-z-indekserem-i-top-k-bloków)) wyklucza warstwy z dzielonym KV.

**Efekt.** Commity i PR nie podają pomiarów. Interpretacja: pamięć KV i zapisy do cache skalują się z liczbą warstw-właścicieli, a warstwa czytająca oszczędza `2 * kv_dim / (q_dim + 2 * kv_dim)` swojej projekcji QKV.

**Koszty i ograniczenia.** Działa tylko dla modeli trenowanych z tym podziałem (`kv_source_layer_index` w konfiguracji). Pętle warstw nie mogą dzielić KV (`ScheduleError::LoopingAndSharedKVCache`). Konfiguracja eksportera musi pasować do trybu: w HEAD komentarz „TODO: Fix lalamo config, those two must be None if kv sharing.”

**Jak przenieść do innych silników.** KV cache przydzielać tylko warstwom-źródłom, a warstwom czytającym podawać widok cache źródła, bez zapisu. Projekcję tych warstw zawęzić do Q. llama.cpp b12110 robi to w `gemma3n.cpp` i `gemma4.cpp` (`hparams.has_kv(il)`), ale przy scalonej wadze `wqkv` mnoży całą macierz i bierze widok Q, więc oszczędność obliczeń wymaga osobnej wagi Q.

**Przydatność dla unpolar.** Brak. `qwen35` nie ma współdzielenia KV: każda z 6 warstw attention ma własne K i V (12,6 MB w ledgerze iOS), a 18 warstw Gated DeltaNet ma stan rekurencyjny, nie KV. Wprowadzenie podziału wymagałoby innego modelu, czyli zmiany reguł basal.

### T49. QSA: rzadka attention blokowa z indekserem i top-k bloków

![T49: QSA: rzadka attention blokowa z indekserem i top-k bloków](trymirai--uzu/t49.svg)

| | |
| --- | --- |
| Kategoria | `attention` |
| Commity | [`fd8a7517c7e4`](https://github.com/trymirai/uzu/commit/fd8a7517c7e446ccd4bece123a1ee5b173e53744) wprowadzenie: klucze indeksera jako średnia bloku w `AttentionPrepare`, [`6c3e3176ca13`](https://github.com/trymirai/uzu/commit/6c3e3176ca133719ece1b88e0b04035706aefa06) rzadka attention simdgroup, [`7e949d3156f8`](https://github.com/trymirai/uzu/commit/7e949d3156f82f3d60197b36613fabe51000e9c6) rzadka attention MXU, [`b226ccacd169`](https://github.com/trymirai/uzu/commit/b226ccacd1691d8d4772d9ab5a3f2697e5b33641) strojenie: odczyt bloków zamiast slotów, [`45cd49160846`](https://github.com/trymirai/uzu/commit/45cd4916084610ca351b167b8b38e80c8c3745a3) `AttentionBlockScore`, [`91fc4169c174`](https://github.com/trymirai/uzu/commit/91fc4169c174941151db976e6b48975e0271ed6a) bloki z drzewa draftów (semantyka), [`e0a9693f3c87`](https://github.com/trymirai/uzu/commit/e0a9693f3c87209fb62e9cac32041badea7d01d6) podłączenie do runtime, [`eb71de5cb015`](https://github.com/trymirai/uzu/commit/eb71de5cb015e9d293951425ae355139ddc00d54) port na Vulkan, [`068b881f9a5a`](https://github.com/trymirai/uzu/commit/068b881f9a5a9f6484225211caa05ccc59ce11e2) poprawka: scratch zapytań przed indekserem, [`00c6bb7a9f7b`](https://github.com/trymirai/uzu/commit/00c6bb7a9f7be8a8d7adbcfcc1814e3113a19f18) strojenie: pomijanie dopełnionych wierszy |
| PR | [#1163](https://github.com/trymirai/uzu/pull/1163), [#1203](https://github.com/trymirai/uzu/pull/1203), [#1204](https://github.com/trymirai/uzu/pull/1204), [#1210](https://github.com/trymirai/uzu/pull/1210), [#1212](https://github.com/trymirai/uzu/pull/1212), [#1236](https://github.com/trymirai/uzu/pull/1236), [#1241](https://github.com/trymirai/uzu/pull/1241), [#1365](https://github.com/trymirai/uzu/pull/1365), [#1387](https://github.com/trymirai/uzu/pull/1387), [#1390](https://github.com/trymirai/uzu/pull/1390) |
| unpolar | **brak**: QSA wymaga modelu trenowanego z indekserem, a attention `qwen35` jest gęsta; indekser i rzadkie kernele istnieją tylko na Metalu i Vulkanie, a CPU uzu odrzuca takie konfiguracje |

**Problem.** Przy długim kontekście koszt attention i odczyt KV rosną liniowo z liczbą kluczy, choć dla danego zapytania liczy się mała ich część. QSA (nazwa z kodu uzu; commity nie rozwijają skrótu) wybiera dla każdej pozycji zapytania budżet bloków kluczy tanim indekserem i liczy attention tylko na nich oraz na niepełnym bieżącym bloku.

**Mechanizm.**

1. Klucze indeksera ([#1163](https://github.com/trymirai/uzu/pull/1163)): `AttentionPrepare` z `block_mean` zapisuje dla każdego pełnego bloku `compression_ratio` tokenów średnią jego kluczy, po normie, RoPE i kwantyzacji INT8. Budżet bloków to `token_budget / compression_ratio` (`SparseAttentionIndexerConfig`).
2. Ocena bloków `AttentionBlockScore` ([#1212](https://github.com/trymirai/uzu/pull/1212), `block_score.metal`): INT8 q × INT8 klucz bloku, wynik = suma po 4 głowach indeksera `q_scale * relu(q·k)` razy skala klucza; na M5 MMA int8 na MXU, przed M5 MMA half. Bloki wybiera `RadixTopKSmall` ([T50](#t50-radix-top-k-na-gpu-dla-puli-kandydatów-i-wyboru-bloków)).
3. Rzadka attention: `AttentionMatrix` z `IS_SPARSE=true` ([#1203](https://github.com/trymirai/uzu/pull/1203), [#1204](https://github.com/trymirai/uzu/pull/1204)); kafel to głowy GQA jednej pozycji, które dzielą wybrane bloki. [#1210](https://github.com/trymirai/uzu/pull/1210): „One block has 4 slots. With this change, there is no need for a block to slots kernel after top-k”; klucze bloku leżą obok siebie, więc wątek robi jeden odczyt `uint4` zamiast 4 gatherów. Niepełny blok bieżący jest zawsze widoczny (`SparseKeys` w `mask.h`).
4. Później: bloki domknięte w drzewie draftów ([#1236](https://github.com/trymirai/uzu/pull/1236)), scratch zapytań przydzielany przed indekserem, by nie tworzyć fałszywej bariery z top-k ([#1387](https://github.com/trymirai/uzu/pull/1387)), pomijanie dopełnionych wierszy ([#1390](https://github.com/trymirai/uzu/pull/1390)) i port na Vulkan ([#1365](https://github.com/trymirai/uzu/pull/1365)).

**Efekt.**

- Commit #1163 (sprzęt nienazwany, kernel prepare): „contiguous lane + unroll, 15% faster”.
- PR #1387: „Query scratch before indexer: verify −96 µs at 4k.”
- PR #1390: „Registers 126 → 110, spill (16B) removed” (bez czasu).
- Pozostałe PR nie podają pomiarów; nie ma pomiaru całej QSA wobec gęstej attention.

**Koszty i ograniczenia.** Kernele rzadkie mają `HEAD_DIM == 256`; QSA wymaga BF16 i attention causal bez okna, ring buffera, dzielonego KV, sinks i biasów („sparse attention requires causal, no KV sharing, sinks, biases or sliding window”). Ocena bloków na Metalu ma tylko wariant 4 głów po 128. Na CPU i WebGPU indekser to `Unsupported`. Każdy krok dokłada prepare indeksera, ocenę bloków i top-k.

**Jak przenieść do innych silników.** Oceniać bloki (średnie kluczy) zamiast tokenów i podawać kernelowi attention identyfikatory bloków czytanych ciągłymi wektorami. llama.cpp ma pokrewne DeepSeek Sparse Attention, ale maskuje niewybrane tokeny w gęstej attention, co oszczędza pamięć, nie obliczenia ([raport llama.cpp, T42](ggml-org--llama.cpp.md#t42-attention-deepseek-mla-z-kv-cache-z-samego-latentu-i-sparse-attention-z-indekserem-top-k)).

**Przydatność dla unpolar.** Brak. QSA potrzebuje wag indeksera w modelu, a `qwen35` ma gęstą attention w 6 warstwach i nie wolno go zastąpić modelem spoza basal. Interpretacja: przy promptach do ok. 1 000 tokenów i tak niewiele kluczy byłoby do pominięcia, a koszt indeksera i top-k doszedłby do każdego ubatcha.

### T50. Radix top-k na GPU dla puli kandydatów i wyboru bloków

![T50: Radix top-k na GPU dla puli kandydatów i wyboru bloków](trymirai--uzu/t50.svg)

| | |
| --- | --- |
| Kategoria | `sampling-output` |
| Commity | [`032f21473494`](https://github.com/trymirai/uzu/commit/032f214734946e443975457fca0493c24e1d9640) wprowadzenie: klucze 64-bit, radix select w wielu dispatchach, [`8a40964f2f39`](https://github.com/trymirai/uzu/commit/8a40964f2f3912af722fae1dbd9d59317dfdcc59) strojenie: 8 partycji dla dużych słowników, [`f271cdfc3e0f`](https://github.com/trymirai/uzu/commit/f271cdfc3e0fd63edef0842779029550191763ad) przepisanie: klucze bf16 i dokładny wybór w jednym dispatchu, [`0f56efe20b5e`](https://github.com/trymirai/uzu/commit/0f56efe20b5e6a8ad4bd53c8ab62ca76bf6c3e75) wyrównane ładowania dla niewyrównanych wierszy, [`e0a9693f3c87`](https://github.com/trymirai/uzu/commit/e0a9693f3c87209fb62e9cac32041badea7d01d6) rozszerzenie: wybór bloków QSA, [`112c12356a82`](https://github.com/trymirai/uzu/commit/112c12356a82cc5ec6c3b5075f87f979ae0f59cd) podział wierszy na fragmenty i scalanie, [`858e82a93f43`](https://github.com/trymirai/uzu/commit/858e82a93f43976ea9fd8e34b8c8a23dd707ad9d) bitonic sort wyników i liczba fragmentów z liczby rdzeni |
| PR | [#617](https://github.com/trymirai/uzu/pull/617), [#632](https://github.com/trymirai/uzu/pull/632), [#1102](https://github.com/trymirai/uzu/pull/1102), [#1106](https://github.com/trymirai/uzu/pull/1106), [#1241](https://github.com/trymirai/uzu/pull/1241), [#1359](https://github.com/trymirai/uzu/pull/1359), [#1416](https://github.com/trymirai/uzu/pull/1416) |
| unpolar | **brak**: unpolar liczy softmax po kilku logitach kodów opcji i nie wybiera top-k po słowniku; uzu używa tego kernela tylko w drafterze spekulacji i w rzadkiej attention QSA |

**Problem.** Drafter potrzebuje dla każdego wiersza logitów draftu najlepszych `candidate_pool_size` tokenów (do 512) ze słownika (w pomiarze #1102 wiersz ma 248K kolumn); QSA potrzebuje najlepszych bloków KV według wyniku indeksera. Sortowanie całego wiersza jest zbędne, a przy kilku wierszach jedna threadgroup na wiersz zostawia większość rdzeni GPU bez pracy.

**Mechanizm.**

1. [#617](https://github.com/trymirai/uzu/pull/617): wynik f32 staje się kluczem 64-bit `(order-preserving f32 key << index_bits) | (index_mask - index)`, więc klucze są różne, a remis wygrywa mniejszy indeks. Radix select z cyframi 10-bit zajmuje `ceil((32 + index_bits)/10)` dispatchy; wiersz dzielą 4 threadgroupy z histogramami w atomikach pamięci urządzenia, a ostatnia scala je i zawęża prefiks. `RadixTopKSmallCollect` zbiera k kluczy i sortuje bitonicznie do `MAX_K = 512`. [#632](https://github.com/trymirai/uzu/pull/632): 8 partycji, gdy `columns >= 131_072`.
2. [#1102](https://github.com/trymirai/uzu/pull/1102): wejściem są logity bf16, więc klucz ma 16 bitów (`top_k_bf16_key`). Dwa przebiegi histogramu po 8 bitów znajdują dokładny k-ty klucz w jednej threadgroup na wiersz (512 wątków, 8 kopii histogramu przeciw rywalizacji atomików, 16 wyników na wątek jako 2 × `uint4`). Trzeci przebieg wypisuje zwycięzców przez prefix sum, remisy rozstrzyga najniższa kolumna, a pętla kończy się po znalezieniu k. Opcja `sorted = false` zostawia kolejność kolumn „for QSA block selection”.
3. [#1106](https://github.com/trymirai/uzu/pull/1106): gdy wiersz nie zaczyna się na granicy 16 bajtów, kernel cofa się o `leading_pad` elementów i maskuje je, zamiast czytać cały wiersz skalarnie.
4. [#1359](https://github.com/trymirai/uzu/pull/1359): przy kilku wierszach każdy wiersz dzieli się na fragmenty po co najmniej 2k kolumn, a drugi przebieg scala zwycięzców fragmentów; kolejność kolumn zachowuje rozstrzyganie remisów.
5. [#1416](https://github.com/trymirai/uzu/pull/1416): wynik sortuje bitonic sort w threadgroup (kroki poniżej 32 przez `simd_shuffle_xor`, większe przez martwą już pamięć histogramów, jedna bariera na krok) zamiast liczenia rang O(k²). Liczba fragmentów to w kodzie `(2 * (cores / rows)).clamp(5, 16)`.

Wywołujący w HEAD: `WeaverDrafter::encode_candidates` (`CANDIDATES_MAX = 512`, [T9](#t9-weaver-drzewo-draftów-z-uczonym-re-rankingiem-confidence-head-i-kształtami-drzewa-per-urządzenie), [T8](#t8-dflash-blokowy-drafter-i-obcięcie-jego-prefillu-oraz-readoutu)) i `select_blocks` w QSA na wynikach F16 ([T49](#t49-qsa-rzadka-attention-blokowa-z-indekserem-i-top-k-bloków)). Bliźniak CPU robi `select_nth` i sortowanie; jest też wersja Vulkan.

**Efekt.**

- PR #632 (sprzęt nie podany): „18% faster for topk in dflash”.
- #1102: „k=512, Weaver 15x248K / 16x16K: - M5 Max: 1.20x / 1.55x (16x16K unsorted: 4.7x)”.
- #1106: „20% faster” (sprzęt i kształt nie podane).
- PR #1359 (ms na krok, sprzęt nie podany): „Top-k row split | Draft top-k fills all cores | −0.08 | 0.6 %”.
- #1416: „Merge 22.2 → 7.5 µs”; „Slice 31.0 → 23.2 µs (M5 Max, batch 8)”; „M5 10-core: up to −28 % at batch 16/32”; „Removes 42-on-40-core wave tail”.

**Koszty i ograniczenia.** k ≤ 512. Od #1102 wynik jest dokładny względem wartości bf16, nie f32. Jedna threadgroup na wiersz jest niedociążona przy kilku wierszach, stąd fragmenty, scalanie i heurystyki z liczby rdzeni. Opis #1416 mówi „clamped 8..16”, a kod w HEAD ma `clamp(5, 16)`.

**Jak przenieść do innych silników.** Top-k z małym k po dużym wierszu na GPU: klucz całkowity zachowujący porządek, histogram starszego bajtu, potem młodszego w wybranym kubełku, dokładny próg k-tego klucza, jeden przebieg emisji i sortowanie tylko k wyników. Przy kilku wierszach dzielić wiersz na fragmenty, by zająć wszystkie rdzenie.

**Przydatność dla unpolar.** Brak. unpolar nie losuje tokenów ani nie wybiera kandydatów: bierze logity kodów opcji na ostatniej pozycji i liczy po nich softmax float32 z temperaturą. Nie ma tu top-k po słowniku ani po blokach KV, a model `qwen35` ma gęstą attention, nie QSA.

### T51. Drafting sprzężony z samplingiem przez wspólny szum Gumbela

![T51: Drafting sprzężony z samplingiem przez wspólny szum Gumbela](trymirai--uzu/t51.svg)

| | |
| --- | --- |
| Kategoria | `speculative-decoding` |
| Commity | [`fcfdfa2ba3aa`](https://github.com/trymirai/uzu/commit/fcfdfa2ba3aa3306b71eca6b5ee4a05c8fe28610) wprowadzenie: `speculator_sample` na CPU z szumem samplera GPU, [`6ba52914d15a`](https://github.com/trymirai/uzu/commit/6ba52914d15aef5c8e408d50789d734189f24bf4) strojenie: „better seed derivation” i limit liczby spekulowanych tokenów, [`762cba252694`](https://github.com/trymirai/uzu/commit/762cba25269434dbf58c0834231fa28092c1ac2b) przeniesienie do kernela `WeaverTopChildren` (seed per głębokość), usunięcie `speculator_sample`, [`9297d126f3b4`](https://github.com/trymirai/uzu/commit/9297d126f3b46ba07d003684b25b8e4f4e0dae70) przycinanie drzewa szumem identycznym z samplerem (`target_gumbel_noise`), [`52eed7da2718`](https://github.com/trymirai/uzu/commit/52eed7da27185ac8fe22bce0882cd1c88260e0fb) seedy węzłów weryfikatora liczone na GPU z pozycji |
| PR | [#50](https://github.com/trymirai/uzu/pull/50), [#160](https://github.com/trymirai/uzu/pull/160), [#640](https://github.com/trymirai/uzu/pull/640), [#1042](https://github.com/trymirai/uzu/pull/1042), [#1080](https://github.com/trymirai/uzu/pull/1080) |
| unpolar | **brak**: unpolar nie losuje tokenów; czyta deterministycznie softmax z temperaturą po logitach kodów opcji, więc nie ma samplera ani draftu do sprzęgania |

**Problem.** Przy samplingu stochastycznym draft musi trafić w losową próbkę modelu docelowego. Jeśli drafter i model docelowy losują niezależnie, nawet identyczne rozkłady często dają różne tokeny. Klasyczna weryfikacja (rejection sampling z ilorazem p/q) wymaga z kolei skalibrowanych prawdopodobieństw draftu.

**Mechanizm.**

1. Model docelowy losuje metodą Gumbel-max: `argmax(logits/T + G)`, gdzie G = −log(−log(u)), a u pochodzi z licznikowego RNG Philox z seedem przypisanym do tokenu ([T53](#t53-jeden-fused-kernel-samplingu-bitmask-temperatura-top-k-top-p-min-p-i-gumbel-max)).
2. [#50](https://github.com/trymirai/uzu/pull/50): każdy węzeł trie ma `seed`. `speculator_sample` (`generator/gumbel.rs`) wybiera dzieci według wagi spekulatora plus szumu z seedem węzła; w wersji usuniętej w #640 to `ln(p) + gumbel_float(seed, revidx(token, vocab_size))`, gdzie `revidx` odtwarza układ szumu samplera GPU (które słowo Philox przypada na który indeks tokenu). Pierwsze wybrane dziecko jest rozwijane dalej, do `TrieCreationConfig.width = 4` rodzeństwa na węzeł. Opis PR: „Guuumbel speculator trick: both speculator and llm sample via gumbel max trick using the same noise for increased acceptance rate”.
3. [#640](https://github.com/trymirai/uzu/pull/640): ten sam szum (`gumbel_noise` z `gumbel_revidx`) przeszedł do kernela `WeaverTopChildren` z seedem `depth_seeds[depth]`, a funkcja CPU zniknęła.
4. HEAD: seedy wyprowadza się z pozycji, `prng.derive(root_position + depth)` w `dflash_tfm.rs` dla głębokości draftu i `prng_derive(prng_seed, root_position + depth)` w `linearize_tree.metal` dla węzłów weryfikatora ([T10](#t10-budowa-drzewa-draftów-na-gpu-bez-przerwy-na-cpu-między-drafterem-a-weryfikatorem)). Szum zależy więc tylko od pozycji bezwzględnej, nie od gałęzi. `weaver_selection.metal` rankuje dzieci po `logit + noise_scale * gumbel_noise(seed, token, vocab_size)`, gdzie `noise_scale` to temperatura: „The sampler draws argmax(l / T + G) = argmax(l + T G)”.
5. [#1042](https://github.com/trymirai/uzu/pull/1042): przy przycinaniu (`prune_noise_scale` = T / `prune_sigma`) kernel używa `target_gumbel_noise`, który odtwarza 24-bitowe u samplera („The noise the target sampler adds for this token”); ranking dzieci używa 32-bitowego u.
6. Akceptacja to porównanie tokenów ([T7](#t7-weryfikacja-drzewa-draftów-w-jednym-przebiegu-modelu-docelowego)), bez ilorazu p/q.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Drafter i sampler muszą dzielić ten sam RNG, układ szumu (`revidx`) i wyprowadzanie seedów, na każdym backendzie (Metal, Vulkan, CPU, slang); każda zmiana samplera wymaga zmiany kerneli draftu. Bit w bit zgodne jest tylko przycinanie: ranking dzieci zamienia słowo Philox na u inaczej (32 bity) niż sampler (24 bity). Interpretacja: przy `Greedy` szumu nie ma i technika nic nie zmienia, a zysk przy temperaturze zależy od tego, jak blisko rozkład draftu jest rozkładu modelu docelowego. Interpretacja: token w każdej pozycji to własna próbka Gumbel-max modelu docelowego z seedem tej pozycji, więc w HEAD strumień wyjścia nie zależy od tego, czy spekulacja jest włączona.

**Jak przenieść do innych silników.** Silnik, którego sampler robi Gumbel-max z licznikowym RNG kluczowanym seedem i pozycją, może rankować kandydatów draftu tym samym szumem i weryfikować przez zwykłe porównanie tokenów. Warunek: drafter zna układ szumu samplera i liczy seed z pozycji bezwzględnej, nie z kolejności losowań.

**Przydatność dla unpolar.** Brak. unpolar nie generuje i nie losuje: po prefillu liczy softmax float32 z temperaturą po logitach kodów opcji na ostatniej pozycji i zwraca prawdopodobieństwa, nie próbkę. Nie ma więc samplera, draftu ani akceptacji, które można by sprzęgać szumem.

### T52. Tańsze pomiary w ścieżce zapytania: subskrypcje IOReport wielokrotnego użytku i statystyki bez kopii na token

![T52: Tańsze pomiary w ścieżce zapytania: subskrypcje IOReport wielokrotnego użytku i statystyki bez kopii na token](trymirai--uzu/t52.svg)

| | |
| --- | --- |
| Kategoria | `cpu-overhead` |
| Commity | [`26dbd7da8627`](https://github.com/trymirai/uzu/commit/26dbd7da8627a28564741c08e1b2aff85908af8e) statystyki sesji czatu bez kopii na każdy token, [`b1353b1bb765`](https://github.com/trymirai/uzu/commit/b1353b1bb7658e21092b20052a1add26dc9640b9) ten sam uchwyt IOReport przy podziale pomiaru, [`cb91d1d5b672`](https://github.com/trymirai/uzu/commit/cb91d1d5b67268eceed51c988929d4fd4f3b5ac3) jedna subskrypcja IOReport i pomiar energii na żądanie |
| PR | [#543](https://github.com/trymirai/uzu/pull/543), [#798](https://github.com/trymirai/uzu/pull/798), [#1308](https://github.com/trymirai/uzu/pull/1308) |
| unpolar | **brak**: obie zmiany obniżają koszt pomiaru energii i księgowania tokenów generowania, a nie inferencji; unpolar nie generuje tokenów |

**Problem.** Kod mierzący działa w tej samej ścieżce co zapytanie i sam kosztuje czas. IOReport (prywatna biblioteka Apple z licznikami energii CPU, GPU, ANE i RAM) wymaga utworzenia subskrypcji kanałów, a to jest drogie. Statystyki sesji czatu kopiowały przy każdym tokenie wszystkie dotychczasowe wyniki. Pomiar może też zafałszować sam siebie: w uzu przygotowanie licznika energii było liczone do czasu prefillu.

**Mechanizm.**

1. #543 (zewnętrzny kontrybutor, `session/chat_session.rs`): wektory wyników i czasów są alokowane z góry na `remaining_generate_tokens`, znika `generate_result.tokens.clone()` w każdym kroku, a `build_stats` dostaje wycinki i `&PrefillResult` zamiast `generate_results.to_vec()` i `prefill_result.clone()` przy każdym wywołaniu `build_output`, które idzie co krok dla callbacków postępu. Interpretacja (z notatek): stary kod kopiował wszystkie wcześniejsze wyniki przy każdym tokenie, czyli kwadratowo względem długości odpowiedzi.
2. #798 (`legacy/keisoku/src/power_meter.rs`): `PowerMeter::split` zatrzymywał i uruchamiał miernik od nowa, z nowym uchwytem IOReport przy każdym podziale; teraz woła `handle.stop()` i `handle.start()` na tym samym uchwycie. W `nagare/src/chat/token.rs` `time_prefill_start` jest brany po `energy_recorder.begin()`, więc przygotowanie pomiaru nie wchodzi do czasu prefillu.
3. #1308 (`keisoku/src/device/interval_handle.rs`, `power_meter.rs`, serwer `cli`): subskrypcja IOReport powstaje raz i należy do wątku próbkującego sterowanego komendami Start, Split, Stop i Cancel. Interwał to zapamiętany snapshot bazowy i `sample_delta(start, end)`. Serwer mierzy energię tylko z flagą `--measure-energy` („Collect energy readings during requests on macOS and iOS.”).

**Efekt.**

- PR #1308 (M5 Pro): „Reuse IOReport subscriptions, saving 33–44 ms on tested M5 Pro requests with sampling on”.
- PR #543 (sprzęt i model niepodane, tryb bez thinking): „this is around ~7% faster in the relevant structured output scenarios.”
- #798 nie podaje liczb; jedna z pozycji squash commita to „fix CPU performance regressions”.

**Koszty i ograniczenia.** Serwer domyślnie nie zbiera już energii, a włączony pomiar to dodatkowy wątek. Pomiar energii leży w `crates/legacy` (keisoku, nagare, cli), a statystyki w warstwie sesji; kernele i grafy inferencji się nie zmieniają.

**Jak przenieść do innych silników.** Uchwyty i subskrypcje liczników tworzyć raz na proces i mierzyć różnicą snapshotów zamiast start i stop; pomiar energii włączać jawnie; start stopera stawiać po przygotowaniu instrumentacji; statystyki budować z referencji, bez kopii historii przy każdym kroku.

**Przydatność dla unpolar.** Brak. #543 dotyczy statystyk generowanych tokenów, których unpolar nie ma, a #798 i #1308 obniżają koszt pomiaru energii, nie samej inferencji. Interpretacja: zostaje reguła metodyczna dla programu pomiarów kart O, nie zmiana w produkcie. Jeśli harness mierzący ms na element czyta jakiekolwiek liczniki w procesie rozszerzenia, ich przygotowanie musi leżeć poza mierzonym odcinkiem i być takie samo w przebiegu B0 i w przebiegu ze zmianą; przed #798 uzu liczyło przygotowanie IOReport do czasu prefillu.

### T53. Jeden fused kernel samplingu: bitmask, temperatura, top-k, top-p, min-p i Gumbel-max

![T53: Jeden fused kernel samplingu: bitmask, temperatura, top-k, top-p, min-p i Gumbel-max](trymirai--uzu/t53.svg)

| | |
| --- | --- |
| Kategoria | `sampling-output` |
| Commity | [`b4752bf6c17a`](https://github.com/trymirai/uzu/commit/b4752bf6c17ab1e7d5f9a730d438e4ff69adf471) strojenie osobnych kerneli samplingu, [`a67ed673cc85`](https://github.com/trymirai/uzu/commit/a67ed673cc852a6e63d6b4f4de70c870c1c6805c) wprowadzenie `UnifiedSampling` i usunięcie siedmiu kerneli, [`b6e7e1dbdf95`](https://github.com/trymirai/uzu/commit/b6e7e1dbdf95cc1bebd56de763e59f7a73528783) port na Vulkan, [`112c12356a82`](https://github.com/trymirai/uzu/commit/112c12356a82cc5ec6c3b5075f87f979ae0f59cd) strojenie: wyjście po pierwszym przebiegu bez filtrów |
| PR | [#46](https://github.com/trymirai/uzu/pull/46), [#517](https://github.com/trymirai/uzu/pull/517), [#1188](https://github.com/trymirai/uzu/pull/1188), [#1359](https://github.com/trymirai/uzu/pull/1359) |
| unpolar | **brak**: unpolar niczego nie sampluje; bierze logity kodów opcji na ostatniej pozycji i liczy z nich softmax z temperaturą, bez bitmaski, top-k, top-p, min-p i losowania |

**Problem.** Wybór tokenu po każdym kroku decode to kilka operacji na wierszu logitów o długości słownika (dla Qwen3.5 248 320 pozycji): maska gramatyki (bitmask), temperatura, filtry top-k, top-p i min-p oraz losowanie. Do PR #517 uzu liczyło każdą z nich osobnym kernelem Metal z własnym przebiegiem po słowniku. Top-k i top-p szukały progu logitu wyszukiwaniem binarnym (każdy krok to przebieg po wierszu z redukcją w threadgroup), a filtry zapisywały zamaskowany wiersz do `processed_logits`.

**Mechanizm.**

1. PR #46 stroił jeszcze osobne kernele: `#pragma unroll(4)` w pętlach po słowniku, `fast::log` i `fast::exp`, `select` zamiast gałęzi, limit kroków wyszukiwania binarnego `MAX_ITERS` 20 → 16 i wcześniejsze wyjście top-p, gdy cięcie jest już dokładne.
2. PR #517 usunął kernele argmax, bitmask, gumbel, min_p, temperature, top_k i top_p i dodał jeden `UnifiedSampling` (`backends/metal/kernel/sampling/unified_sampling.metal`, bliźniak CPU `unified_sampling.rs`). Jedna threadgroup 1024 wątków liczy jeden wiersz batcha. Każda funkcja to function constant (w HEAD `is_stochastic`, `has_bitmask`, `has_temperature`, `has_top_k`, `has_top_p`, `has_min_p`), więc pipeline zawiera tylko użyte kroki. Stała `temperature_after_filters` z #517 zniknęła później: w HEAD temperatura działa zawsze przed filtrami.
3. Pierwszy przebieg czyta wiersz raz: nakłada bitmask i temperaturę, liczy online maksimum i normalizator softmaxu (dla top-p i min-p), dodaje szum Gumbela `-log(-log(u))` z generatora Philox (generator licznikowy: liczba zależy tylko od ziarna i pozycji, więc da się ją policzyć ponownie) i redukuje argmax zaszumionych logitów. To trik Gumbel-max: argmax z logit/T plus szum Gumbela jest próbką z softmax(logit/T), więc softmax nie jest ani normalizowany, ani zapisywany.
4. Top-k, top-p i min-p zostawiają zawsze prefiks tokenów uporządkowanych po logicie bez szumu. Kernel sprawdza więc tylko kandydata: liczy tokeny nad nim (top-k), ich masę prawdopodobieństwa (top-p) i porównuje jego logit z maksimum plus log(min_p). Gdy kandydat odpada, następnym jest najlepszy zaszumiony logit wśród tokenów ściśle nad nim. Szumu nie ma w pamięci: kernel inicjalizuje Philox tym samym ziarnem i offsetem i dostaje te same wartości. Najwyżej `MAX_ITERS = 64` przebiegów; nic nie jest sortowane ani zapisywane poza wynikiem.
5. PR #1188 przeniósł kernel do Slang dla Vulkana, więc i tam sampling zostaje na GPU. PR #1359 dodał wyjście po pierwszym przebiegu, gdy nie ma żadnego filtra: „its second full pass over the row was dead work that the compiler kept”.

Interpretacja: test kandydata daje dokładnie próbkę z rozkładu po filtrach. Odrzucony kandydat leży poza prefiksem, więc poza nim leżą też wszystkie tokeny pod nim; pierwszy kandydat, który trafi do prefiksu, jest argmaxem zaszumionych logitów po nadzbiorze prefiksu, a więc i po samym prefiksie.

**Efekt.**

- PR #517 (M5 Max, tokeny na sekundę): „Qwen3.5 0.8B Mirai Medium Quantization: 512 => 545 tps”, „Qwen3.5 2B Mirai Medium Quantization: 315 => 326 tps”, „Qwen3 0.6B: 312 = > 319 tps”, „Gemma-3 1B It: 195 => 199 tps”.
- Commit z PR #1359: „Greedy batch 8, full vocabulary: 15.8 -> 7.2 us (M5 Pro)”. Tabela PR (sprzęt niepodany, krok „14.04 ms”): „Sampling early return | Skips dead second sampling pass | −0.04 | 0.3 %”.
- PR #46 nie podaje pomiarów.

**Koszty i ograniczenia.** Każdy odrzucony kandydat to kolejny pełny przebieg po słowniku. Po 64 przebiegach kernel oddaje bieżącego kandydata, nawet jeśli nie spełnia filtrów. Jedna threadgroup działa na jednym rdzeniu GPU, więc przy batch 1 cały słownik czyta jeden rdzeń. Top-k z top-p działają „równolegle”, a nie kolejno jak w lalamo (komentarz w kernelu: „top_k + top_p combination is not exactly matching lalamo”).

**Jak przenieść do innych silników.** Sampling bez sortowania: jeden przebieg z Gumbel-max, potem test kandydata zamiast wyznaczania progu, licznikowy RNG odtwarzający szum zamiast bufora szumu, a filtry jako stałe specjalizacji kernela. Na CPU ten sam schemat zastępuje częściowe sortowanie słownika dwoma lub kilkoma liniowymi przebiegami.

**Przydatność dla unpolar.** Brak. unpolar nie generuje tokenów: po prefillu pytania bierze logity kodów opcji na ostatniej pozycji i liczy z nich softmax float32 z temperaturą w `BasalRuntime`. Nie ma bitmaski, top-k, top-p, min-p ani losowania, a softmax obejmuje kilka logitów, nie 40 000. Jedyny wspólny element, temperatura, jest w unpolar już zrobiony.

### T54. MoE: od dwuprzebiegowego matmul ekspertów do jednego persistent kernela warstwy

![T54: MoE: od dwuprzebiegowego matmul ekspertów do jednego persistent kernela warstwy](trymirai--uzu/t54.svg)

| | |
| --- | --- |
| Kategoria | `model-architecture` |
| Commity | [`85f732ed1d7c`](https://github.com/trymirai/uzu/commit/85f732ed1d7c813d08728a7c1e05bba9c47a2b63) wprowadzenie: router z top-k, kubełki ekspertów, dwuprzebiegowy matmul, indirect dispatch, [`eab58be42efd`](https://github.com/trymirai/uzu/commit/eab58be42efd9c1066a1c2ef165ff039b94b8724) rozszerzenie: fused decode jednego tokenu i wybór ścieżki po długości, [`9664a1375097`](https://github.com/trymirai/uzu/commit/9664a13750975138c3adc11fea8e5b73a5202619) uproszczenie: pipeline'y tylko dla typu modelu, [`d3cce5090971`](https://github.com/trymirai/uzu/commit/d3cce5090971fb567c7274d9ee4d31df6b597b78) rozszerzenie: RMSNorm i skale w kernelu routera, [`3a11b5d10f15`](https://github.com/trymirai/uzu/commit/3a11b5d10f1561ab430bbd9659e1b13597bc23c2) usunięcie pierwszej generacji, [`798803bba8fc`](https://github.com/trymirai/uzu/commit/798803bba8fc26b2afd61e9a8ae23ab9c16d3994) druga generacja: router, GEMV ekspertów i combine dla decode, [`a6aec1562689`](https://github.com/trymirai/uzu/commit/a6aec1562689ced7ca6c4446551f60c20ff1492e) usunięcie drugiej generacji, [`7c084b0a9081`](https://github.com/trymirai/uzu/commit/7c084b0a90817ecb18100cacf777699e0a1cd46c) wprowadzenie `MoeMega` i ścieżki staged, [`96bd044d66bd`](https://github.com/trymirai/uzu/commit/96bd044d66bdf3e0ed1bb7de11b086255edadf03) strojenie pod M5 Max, [`3decce6998aa`](https://github.com/trymirai/uzu/commit/3decce6998aa588643e2545e20ef2b3d8bd42df3) strojenie harmonogramu i ładowań, [`877f28a15d8a`](https://github.com/trymirai/uzu/commit/877f28a15d8a3ee0d32b864b9950d19607650706) poprawka wyścigu w pamięci threadgroup, [`284e991681c5`](https://github.com/trymirai/uzu/commit/284e991681c5c8733e513d3c9b5a060a5f100bd8) mega tylko do batcha 32 |
| PR | [#37](https://github.com/trymirai/uzu/pull/37), [#53](https://github.com/trymirai/uzu/pull/53), [#410](https://github.com/trymirai/uzu/pull/410), [#542](https://github.com/trymirai/uzu/pull/542), [#886](https://github.com/trymirai/uzu/pull/886), [#1000](https://github.com/trymirai/uzu/pull/1000), [#1267](https://github.com/trymirai/uzu/pull/1267), [#1272](https://github.com/trymirai/uzu/pull/1272), [#1333](https://github.com/trymirai/uzu/pull/1333), [#1339](https://github.com/trymirai/uzu/pull/1339), [#1340](https://github.com/trymirai/uzu/pull/1340), [#1360](https://github.com/trymirai/uzu/pull/1360) |
| unpolar | **brak**: `qwen35` to model gęsty (warianty MoE mają osobną architekturę `qwen35moe`), więc nie ma routera ani ekspertów, a `MoeMega` to kernel Metal dla GPU Apple9 i nowszych |

**Problem.** Warstwa MoE (mixture of experts) wybiera dla każdego tokenu k z E ekspertów, czyli osobnych MLP; dla Qwen3.5-35B-A3B to „router top 8 of 256 experts” (PR #1000). Koszt to głównie odczyt wag wybranych ekspertów. W prefillu tokeny trzeba pogrupować po ekspertach, a w decode pracy jest mało, więc osobne dispatche routera, grupowania, gate/up, down i sumy zostawiają GPU bezczynne między sobą. CPU nie powinien czekać na wynik routingu, żeby rozplanować resztę.

**Mechanizm.**

1. Pierwsza generacja (#37, GPT-OSS): `router_topk.metal` liczy GEMV routera i top-k w jednym kernelu. Histogram tokenów na eksperta ze skanem, rozrzut par (token, k) do kubełków i `gather` do `x_perm`; przebieg A to x @ W13 z aktywacją do bufora f32 `hidden`, przebieg B to hidden @ W2. `tiles.metal` zapisuje na GPU argumenty indirect dispatch, więc CPU nie czyta routingu. #53 dodał ścieżki według długości: „suffix == 1: Single-token fused decode (no scatter/gather)”, do 32 GEMV, powyżej GEMM; w decode przebieg B liczy od razu ważoną sumę. #542 przeniósł RMSNorm wejścia routera i skale do kernela routera. #886 usunął całość („trait Mlp, configs and dsl indirect dispatch are intentionally kept”).
2. Druga generacja (#1000): kernele tylko dla decode, `MoeRouterTopK` (jedna simdgroup na token), `MoeGemv` na blokach gęstego GEMV i `MoeCombine` z shared expert; „The kernels support exactly what the Qwen3.5 and Qwen3.6 35B MoE models use and nothing else.” #1267 usunął je po czterech tygodniach.
3. Trzecia generacja (#1272, `backends/metal/kernel/moe/`): `MoeMega` to persistent kernel całej warstwy. Stała siatka threadgroup (dla batch 1 na GPU do 16 rdzeni `8 * gpu_core_count`) przechodzi fazy router → gate/up → down → wyjście, synchronizowane licznikami na atomikach w pamięci urządzenia, każdy w osobnej linii 64 B. Przy batch 1 gate/up każdego wybranego eksperta publikuje swój licznik, a down czeka tylko na licznik potrzebnego slotu; ostatni dodaje wiersze w kolejności slotów, więc suma nie zależy od kolejności dojścia. Bezczynne threadgroup w czasie routera czytają biasy i porcję wag shared experts do cache systemowego SoC (`CachePolicy::BypassL1L2`) albo liczą wcześniej gate/up shared experts. Mnożenia idą na MXU (M5), simdgroup matrix 8×8×8 przed M5 albo skalarnie dla batch do 4 ([T2](#t2-gemm-na-jednostkach-macierzowych-m5-mxu-przez-metal-performance-primitives)); wagi są przepakowywane przy ładowaniu ([T34](#t34-przepakowanie-układu-wag-przy-ładowaniu-kafelki-mxu-i-przeplecione-wiersze)). `moe_staged.metal` („Fallback for pre-m3 chips”) to sześć osobnych dispatchy.
4. #1333 i #1339 stroiły harmonogram: shared experts na wolnych workerach od startu, dla batch do 4 kilka ładowań kafelków wag wydanych przed użyciem („Hoist ... to saturate DRAM MLP”). #1340 poprawił barierę: „Keep SIMDgroups 1-3 from overwriting ctx.tgm before SIMDgroup 0 finishes GateUpBlock::activate”.
5. W HEAD, po #1360: mega, gdy `supports_dynamic_caching` (Apple9 i nowsze) i `batch_dim <= MEGA_MAX_BATCH` (32), w przeciwnym razie staged; przełącznik `UZU_MOE` zniknął. Później doszły format ekspertów MiraiS ([`11d4db65145d`](https://github.com/trymirai/uzu/commit/11d4db65145dee524134ddf1a32f1678c6d1ceee), [T27](#t27-wagi-kodowane-kratowo-trellis-qtip-z-transformacją-kroneckera-aktywacji)) i MoE dla Vulkana ([`76e4a934374d`](https://github.com/trymirai/uzu/commit/76e4a934374dbe09bdadddfd1f2269a7c2529466), [T58](#t58-backend-vulkan-kernele-slang-planner-matmul-i-cooperative-matrix-int8-oraz-fp16)).

**Efekt.**

- Commit #37 (sprzęt i model niepodane): „x2.1 faster two pass moe matmul”, „performance optimization, +-60 t/s”.
- Komentarz w `moe_mega.metal` (#1272): „Hoist all loads for the slice window ahead of unbroken fgemm16x16x16s (2-fgemm bursts run ~1.8x slower on M5).”
- Pozostałe commity i PR nie podają pomiarów; `BENCHMARKS.md` opisuje tylko metodę (batch 1–8 i potęgi dwójki do 1024).

**Koszty i ograniczenia.** Trzy implementacje w 14 miesięcy, dwie usunięte w całości. Persistent kernel z aktywnym czekaniem wymaga gwarancji postępu wszystkich threadgroup, stąd Apple9+ i limit batcha 32. Każdy kształt to stała specjalizacji, więc dla każdego batcha powstaje osobny pipeline (Interpretacja: kompilacja przy pierwszym użyciu). Ręczna synchronizacja jest krucha, co pokazał wyścig poprawiony w #1340.

**Jak przenieść do innych silników.** Dla decode MoE na GPU: jeden kernel warstwy z licznikami per slot zamiast globalnych barier, deterministyczna suma w kolejności slotów, bezczynne grupy wątków czytające z wyprzedzeniem następne wagi i osobna ścieżka wielu dispatchy tam, gdzie GPU nie gwarantuje postępu. Routing powinien zostać na GPU (indirect dispatch).

**Przydatność dla unpolar.** Brak. `qwen35` (Qwen3.5-0.8B) to model gęsty: każda z 24 warstw ma jedno MLP, bez routera i ekspertów. Nawet dla modelu MoE `MoeMega` działa tylko na GPU Apple9+ i zyskuje w decode i małych batchach weryfikacji, a iOS w unpolar liczy na CPU.

### T55. N-gram embeddings z tabeli na dysku: deduplikacja odczytów, ominięcie page cache i overlap z GPU

![T55: N-gram embeddings z tabeli na dysku: deduplikacja odczytów, ominięcie page cache i overlap z GPU](trymirai--uzu/t55.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`2aace1236ee6`](https://github.com/trymirai/uzu/commit/2aace1236ee60a521669db76de12801be505f173) wprowadzenie: n-gram embeddings z tabeli czytanej z dysku, [`ffe9c8f0802c`](https://github.com/trymirai/uzu/commit/ffe9c8f0802cacf161adbb1806117d1acb385e31) deduplikacja, współbieżne odczyty bez page cache, overlap pierwszych warstw, [`83a6e20b427c`](https://github.com/trymirai/uzu/commit/83a6e20b427c5734654297f64be77cca3536f0c1) kwantyzowana tabela ze skalami w RAM, [`cc0bd2249707`](https://github.com/trymirai/uzu/commit/cc0bd22497071eda75376c03dbf6ceca19a62176) pełny overlap w prefillu i decode, [`112c12356a82`](https://github.com/trymirai/uzu/commit/112c12356a82cc5ec6c3b5075f87f979ae0f59cd) odczyt wierszy draftu w trakcie budowy drzewa, [`284e991681c5`](https://github.com/trymirai/uzu/commit/284e991681c5c8733e513d3c9b5a060a5f100bd8) geometryczna rampa kawałków prefillu, [`cb2b8dc91980`](https://github.com/trymirai/uzu/commit/cb2b8dc91980f25a804c0ede07d9696b9e8d270c) rekord wiersza z kodami, skalami i korektami |
| PR | [#1169](https://github.com/trymirai/uzu/pull/1169), [#1239](https://github.com/trymirai/uzu/pull/1239), [#1311](https://github.com/trymirai/uzu/pull/1311), [#1329](https://github.com/trymirai/uzu/pull/1329), [#1359](https://github.com/trymirai/uzu/pull/1359), [#1360](https://github.com/trymirai/uzu/pull/1360), [#1368](https://github.com/trymirai/uzu/pull/1368) |
| unpolar | **brak**: `qwen35` nie ma tablic n-gramów, a jego wagi to zmapowany plik Q8_0, w którym skala już leży obok 32 kodów bloku |

**Problem.** N-gram embeddings dodają do strumienia rezydualnego wiersze ogromnej tablicy adresowane haszami poprzednich tokenów. Komentarz w `embedding_table_disk.rs`: „Used in ngram embeddings (e.g., Qwen3.8-Flash-Next's has a ~100GB table)”. Takiej tablicy nie da się trzymać w RAM, więc każdy token każdej warstwy z n-gramami wymaga losowych odczytów z dysku, a GPU czeka na ich wynik.

**Mechanizm.**

1. #1169: hasz liczony na CPU dla każdego tokenu i każdej głowy (rzędy 2 do `ngram_size`): `hash = token * multipliers[0]`, potem XOR z wcześniejszymi tokenami pomnożonymi przez kolejne mnożniki; wiersz to `hash % head_vocab_sizes[head] + head_offset`. `EmbeddingTableDisk` czyta wiersze z pliku safetensors przez `read_exact_at` i nigdy ich nie mapuje. Na GPU projekcje klucza i wartości, bramka `NGramGate` i przyczynowa konwolucja `NGramConvInject` dodają wynik do strumienia. Odczyty były na początku szeregowe i blokujące.
2. #1239: `open_random_access` ustawia `F_RDAHEAD=0` i `F_NOCACHE=1` na Apple, `POSIX_FADV_RANDOM` na Linuksie i Androidzie oraz `FILE_FLAG_RANDOM_ACCESS` na Windows. `lookup` czyta „each distinct id once per table” dla wszystkich warstw batcha naraz, w puli FIFO 32 wątków („Not rayon, because rayon spins before sleeping”). Warstwy przed pierwszą warstwą z n-gramami idą w osobnym command buffer i liczą się w trakcie odczytu.
3. #1329: w prefillu kawałek 0 to reszta z dzielenia przez 1024, więc jest najmniejszy; w decode wszystkie warstwy po warstwie z n-gramami są kodowane z niezainicjowanym buforem wierszy, który `fill_rows` wypełnia tuż przed submitem.
4. #1359: wiersze najbardziej prawdopodobnych węzłów draftu są czytane w trakcie budowy drzewa, a weryfikacja używa ich ponownie ([T9](#t9-weaver-drzewo-draftów-z-uczonym-re-rankingiem-confidence-head-i-kształtami-drzewa-per-urządzenie)).
5. #1360: `plan_ngram_prefill_chunks` dzieli prefill na rosnące kawałki: pierwszy 256 tokenów, każdy następny do 11/5 poprzedniego. Komentarz: „GPU prefill (~125 us/tok) is ~2.2x slower than NVMe n-gram reads (~55 us/tok at QD=64)”. Interpretacja: przy 8 000 tokenach i limicie kawałka 4 096 funkcja daje 256, 563, 1 238, 1 858 i 4 085.
6. #1311 trzymał kody kwantyzowanej tablicy na dysku, a skale i korekty w RAM. #1368 zapisuje wiersz jako jeden rekord `codes | scales | corrections`, czytany jednym odczytem i rozdzielany w `fill_rows` („no alignment since we read from disk”).

**Efekt.**

- PR #1329 (M4 Max, „Qwen4 shape with random weights”), czas prefillu i odsłonięty czas odczytu kawałków 0 i 1, przed → po: bez speculatora „1263 ms” → „1260 ms”, „39 ms” → „36 ms”, „0.5 ms” → „0.0 ms”; speculator 16: „1273 ms” → „1266 ms”, „37 ms” → „28 ms”, „0.6 ms” → „0.5 ms”. „Ngrams are essentially entired overlapped now.”
- PR #1359 (sprzęt niepodany): „N-gram read-ahead | SSD reads hidden behind tree | −0.31 | 2.2 %”.
- PR #1368: „This should free up about 800mb of RAM on quantized Qwen4.”
- #1239: „These are speculative changes for now”; komentarz: „On macOS, Metal IO (`MTLIOCommandQueue`) seems to be slower (~2-5x) for small random reads.”

**Koszty i ograniczenia.** Pierwszy kawałek nadal odsłania 28–36 ms odczytu (PR #1329). Kodowanie pracy GPU na bufor wypełniany później wymaga backendu, który na to pozwala („I thought this was illegal on vulkan”), a autor nazywa kod overlapu „pretty ugly and leaky”. Liczba wątków nie jest strojona per urządzenie. Bez page cache każdy powtórny odczyt idzie do SSD; deduplikacja działa tylko w obrębie batcha. Nowy układ rekordu zmienia format eksportu, a wasm nie ma tej ścieżki.

**Jak przenieść do innych silników.** Tablica większa niż RAM: odczyty pozycyjne z wyłączonym readahead i page cache, deduplikacja identyfikatorów w batchu, pula wątków, która śpi zamiast kręcić się, rekord wiersza razem z jego skalami, praca GPU niezależna od wierszy kodowana najpierw i mały pierwszy kawałek prefillu.

**Przydatność dla unpolar.** Brak. `qwen35` nie ma tablic n-gramów, a cały model to zmapowany plik Q8_0 (575,6 MB dla `pico-t`), czytany przez page cache; w ledgerze iOS zmapowane wagi to 1,0 MB, a wyłączenie mapowania jest zakazane. Rekord „kody + skala” Q8_0 ma już w bloku 32 wag.

### T56. Jeden załadowany model dla wielu sesji czatu

![T56: Jeden załadowany model dla wielu sesji czatu](trymirai--uzu/t56.svg)

| | |
| --- | --- |
| Kategoria | `memory` |
| Commity | [`ebfb07085dcb`](https://github.com/trymirai/uzu/commit/ebfb07085dcbebfeb2d651ce9aa262bd611db23e) wprowadzenie `ChatInstance` współdzielonej przez sesje |
| PR | [#733](https://github.com/trymirai/uzu/pull/733) |
| unpolar | **brak**: llama.cpp już oddziela wagi (`llama_model`) od stanu (`llama_context`), a unpolar ma w handlerze jeden model i jeden kontekst z dwiema sekwencjami |

**Problem.** Przed PR #733 `engine.chat(model, config)` tworzyło `ChatSession::new(...)`, które ładowało wagi, tokenizer i konfigurację osobno dla każdej sesji. Aplikacja z kilkoma rozmowami naraz płaciła więc czas ładowania i pamięć wag tyle razy, ile miała sesji.

**Mechanizm.** PR #733 dzieli to na dwa kroki (`crates/uzu/src/engine/mod.rs`, `crates/nagare/src/chat/chat_instance.rs`; w HEAD `crates/legacy/nagare/...`):

1. `engine.chat_instance(model, config)` tworzy `ChatInstance`: „A loaded chat backend instance (model weights, tokenizer, configuration). Cloning is cheap and shares the underlying instance, so multiple [`ChatSession`]s can be created from one [`ChatInstance`] without loading the model again.” W środku jest `Arc<dyn ChatTokenInstance>` albo `Arc<dyn ChatMessageInstance>`, zależnie od backendu.
2. `engine.chat_with_instance(&instance)` tworzy sesję na istniejącej instancji. Każda sesja ma własny stan rozmowy. Stare `engine.chat(model, config)` to teraz złożenie obu kroków, więc zachowanie dla jednej sesji się nie zmienia.
3. Przykłady w Rust, Pythonie, Swifcie i TypeScripcie; przykład Swift tworzy dwie sesje na jednej instancji modelu `alibaba:qwen3.5:0.8b:mirai:mirai-m:4` („The second session reuses the already-loaded weights instead of loading the model again.”).

**Efekt.** Commity i PR nie podają pomiarów. Interpretacja: pamięć rośnie z liczbą sesji o stan każdej z nich (KV cache, stan rekurencyjny, historia), a nie o wagi, a druga i kolejne sesje nie płacą czasu ładowania.

**Koszty i ograniczenia.** Interpretacja: instancja jest współdzielona przez `Arc`, więc wagi zostają w pamięci, dopóki istnieje ostatnia sesja albo ostatni klon instancji. Commit nie mówi, czy sesje mogą liczyć jednocześnie na tej samej instancji, ani nie dzieli pamięci stanu między sesjami (wspólny prefiks to osobna technika, [T24](#t24-reużycie-kv-między-zapytaniami-snapshot-stałego-prefiksu-kolejne-tury-i-prefiks-tekstu)).

**Jak przenieść do innych silników.** Oddzielić obiekt z wagami i tokenizerem od obiektu ze stanem rozmowy, a w API publicznym pozwolić tworzyć wiele obiektów stanu na jednym obiekcie wag. Przy wagach mapowanych z pliku kilka procesów i tak dzieli strony page cache, więc zysk dotyczy głównie wag kopiowanych do pamięci GPU lub przepakowanych.

**Przydatność dla unpolar.** Brak. W llama.cpp ten podział już jest: `llama_model_load_from_file` ładuje wagi raz, a każdy `llama_context` ma własny KV cache i stan rekurencyjny. unpolar ma w handlerze rozszerzenia jeden model i jeden kontekst z `n_seq_max` 2 (stan elementu i pytanie), liczy jeden element naraz, a wagi są zmapowane z pliku. Aplikacja zawierająca rozszerzenie nie liczy inferencji, więc nie ma drugiego miejsca, które ładowałoby ten sam model.

### T57. Kwantyzowane tablice embeddingów: osobne wejście i wyjście, PLE i kratowy D4S4

![T57: Kwantyzowane tablice embeddingów: osobne wejście i wyjście, PLE i kratowy D4S4](trymirai--uzu/t57.svg)

| | |
| --- | --- |
| Kategoria | `quantization` |
| Commity | [`49101b1ccde0`](https://github.com/trymirai/uzu/commit/49101b1ccde0d0e9e3524ddaa1dd65c1d3aea2e0) wprowadzenie: osobne kwantyzowane tablice wejścia i wyjścia, [`9bc4cbdadd57`](https://github.com/trymirai/uzu/commit/9bc4cbdadd575e3f3111c86a390241141abf4655) rozszerzenie: kwantyzowane PLE i wspólny `WeightMatrix`, [`40cc9df7c91a`](https://github.com/trymirai/uzu/commit/40cc9df7c91a2f94aa6be97b4778dec69e2d2d33) untied readout przez `LinearMatmul` (A8W8/A8W4), [`4d880766f5a4`](https://github.com/trymirai/uzu/commit/4d880766f5a4137b63d56c3924e7a2e403b0ccc6) jeden kernel lookupu i format kratowy D4S4, [`56d4e35080b4`](https://github.com/trymirai/uzu/commit/56d4e35080b423123be181513f2923db18683a5a) rozszerzenie: lookup 2-bitowy i obrócone tablice, [`db3c981d929b`](https://github.com/trymirai/uzu/commit/db3c981d929bd1988a038d6e2ab30eed928c9191) wiązana tablica w formacie Trellis, [`83a6e20b427c`](https://github.com/trymirai/uzu/commit/83a6e20b427c5734654297f64be77cca3536f0c1) kwantyzowana tablica n-gramów z dysku |
| PR | [#70](https://github.com/trymirai/uzu/pull/70), [#693](https://github.com/trymirai/uzu/pull/693), [#862](https://github.com/trymirai/uzu/pull/862), [#876](https://github.com/trymirai/uzu/pull/876), [#1198](https://github.com/trymirai/uzu/pull/1198), [#1202](https://github.com/trymirai/uzu/pull/1202), [#1311](https://github.com/trymirai/uzu/pull/1311) |
| unpolar | **brak**: tablica embeddingów `pico-t` jest już Q8_0, wiązana z LM head i mapowana z pliku; D4S4 (ok. 2 bity na wagę) łamie regułę Q8_0, a `qwen35` nie ma PLE ani osobnej tablicy wyjścia |

**Problem.** Tablica embeddingów ma rozmiar słownik × wymiar modelu, a modele z PLE (per-layer embeddings, osobny wektor na token dla każdej warstwy, jak w Gemma) mają takich tablic wiele. W bf16 to gigabajty, choć lookup czyta tylko wiersze tokenów z batcha.

**Mechanizm.**

1. Przed [#70](https://github.com/trymirai/uzu/pull/70) uzu miał kwantyzowaną tylko tablicę wiązaną (wejście i LM head z tych samych wag). #70 dodał `QuantizedEmbeddingLookup::new_untied_input` z osobnymi tensorami `input_weights`, `input_scales`, `input_biases`, więc tablica wejścia i readoutu mogą mieć różne formaty.
2. [#693](https://github.com/trymirai/uzu/pull/693): PLE ładuje się w bf16 albo w formacie kwantyzowanym według specyfikacji, a `WeightMatrix` parsuje specyfikację raz dla wszystkich bloków.
3. [#862](https://github.com/trymirai/uzu/pull/862): niewiązany readout idzie przez wspólną ścieżkę `LinearMatmul`, więc może liczyć się na aktywacjach int8 ([T14](#t14-kwantyzacja-aktywacji-do-int8-a8w8-a8w4-i-iloczyny-int8-na-mxu)) z własnym obrotem RHT wejścia ([T12](#t12-randomized-hadamard-transform-incoherence-processing-z-fuzją-w-normie-embeddingu-i-epilogu-gemm)).
4. [#876](https://github.com/trymirai/uzu/pull/876) scalił kernele lookupu. W HEAD `InputEmbeddingLookup` (`metal/kernel/embedding/input_embedding_lookup.metal`) ma `EmbeddingTableKind` `Dense`, `Quantized` (kody U2, U4, U8 albo I8, warianty scale+bias, zero-point i symetryczny, [T3](#t3-afiniczna-kwantyzacja-grupowa-wag-skala-z-biasem-lub-zero-pointem-wariant-symetryczny-i-grupa-16)) oraz `D4S4`. Wątek dekoduje jedną wartość, a z `hadamard_size` cztery i od razu nakłada obrót Hadamarda wyjścia; `first_row` pozwala czytać wycinek słownika.
5. D4S4 (`LatticeSpec` z lalamo, rodzaj `d4`): jeden bajt na 4 kolumny wskazuje punkt kraty D4 w kodebooku 256 × `char4`, 4-bitowy indeks na 64 kolumny wybiera jedną z 16 skal `ladder` (half), a do tego skala wiersza: `scales[token] * ladder[idx] * point[dim % 4] * input_scale`. Interpretacja: to ok. 2 bity na wagę i 1/16 bitu na indeksy.
6. Dalsze formaty: lookup 2-bitowy i obrócone tablice dla modeli „kvs-dash” ([#1198](https://github.com/trymirai/uzu/pull/1198)), gather wierszy z tablicy Trellis dla wiązanego embeddingu ([#1202](https://github.com/trymirai/uzu/pull/1202), [T27](#t27-wagi-kodowane-kratowo-trellis-qtip-z-transformacją-kroneckera-aktywacji)) i kwantyzowana tablica n-gramów czytana z dysku ([#1311](https://github.com/trymirai/uzu/pull/1311), [T55](#t55-n-gram-embeddings-z-tabeli-na-dysku-deduplikacja-odczytów-ominięcie-page-cache-i-overlap-z-gpu)).

**Efekt.**

- PR #693: „Gemma-4 E2B 4-bit: PLE 4.7→1.3 GB”.
- #70, #862, #876, #1198, #1202 i #1311 nie podają pomiarów.

**Koszty i ograniczenia.** Osobne tablice wejścia i wyjścia to dwie kopie słownika zamiast jednej; to ma sens dla modeli z niewiązanymi tablicami. Interpretacja: lookup czyta tylko wiersze tokenów batcha, więc format zmienia głównie rozmiar wag, a nie czas. D4S4 i Trellis potrzebują konwersji modelu w lalamo.

**Jak przenieść do innych silników.** Tablicę, z której czyta się tylko wiersze, można trzymać w innym formacie niż readout i dekwantyzować tylko pobrane wiersze, z obrotem wyjścia wciągniętym do kernela lookupu. Interpretacja: dla PLE i tablic n-gramów rozmiar tablicy decyduje, czy model w ogóle zmieści się w pamięci.

**Przydatność dla unpolar.** Brak. `pico-t` ma wiązane embeddingi Q8_0 ze słownikiem przyciętym do 40 000 tokenów, a llama.cpp `ggml_get_rows` dekwantyzuje tylko wiersze tokenów batcha. Tablica leży w zmapowanym GGUF; w ledgerze iOS zmapowane wagi to 1,0 MB, bo czyste strony pliku nie liczą się do `phys_footprint` ([raport llama.cpp, T5](ggml-org--llama.cpp.md#t5-ładowanie-wag-mmap-formaty-ggjt-i-gguf-direct-io-i-leniwe-odczyty-tensorów)). D4S4 i 2-bitowy lookup są poniżej Q8_0 (MODEL-04), osobna tablica wejścia dodałaby drugą kopię słownika, a `qwen35` nie ma PLE. Odczyt tylko kodów odpowiedzi z LM head to osobny pomysł ([T18](#t18-decision-models-klasyfikacja-w-jednym-przebiegu-z-readoutem-tylko-dla-kodów-odpowiedzi)).

### T58. Backend Vulkan: kernele Slang, planner matmul i cooperative matrix int8 oraz fp16

![T58: Backend Vulkan: kernele Slang, planner matmul i cooperative matrix int8 oraz fp16](trymirai--uzu/t58.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`6e9c3a0ab29b`](https://github.com/trymirai/uzu/commit/6e9c3a0ab29bff09d73df7083fc0d6ffa3cfedb1) wprowadzenie: shadery GEMV, [`8f2572cfecf2`](https://github.com/trymirai/uzu/commit/8f2572cfecf20e3847bbcd34f9036d8f7e7d2f07) wprowadzenie: shadery GEMM, [`98553f668a4c`](https://github.com/trymirai/uzu/commit/98553f668a4cc2400ecd609c22763fc160891204) wprowadzenie: planner matmul, [`e971ff5ea51d`](https://github.com/trymirai/uzu/commit/e971ff5ea51de9c187945be783296f75240909b1) attention z kodami int8, [`65cd1cdcf2de`](https://github.com/trymirai/uzu/commit/65cd1cdcf2dec7d517ac60e6aa8ff688d063567d) chunked prefill GDN, [`5fff521e0b26`](https://github.com/trymirai/uzu/commit/5fff521e0b269a5c29334f484ec1a333203239c4) rozszerzenie: natywny i emulowany bf16, [`754a357430c6`](https://github.com/trymirai/uzu/commit/754a357430c614b1fb5a076bcbf566c4a2b4a0ce) rozszerzenie: GEMM na fp16 cooperative matrix, [`01e1f6058d72`](https://github.com/trymirai/uzu/commit/01e1f6058d7278c624e03a7c2abd65f2cc02176f) rozszerzenie: Adreno int8, [`06d0025fb72a`](https://github.com/trymirai/uzu/commit/06d0025fb72a7238b99916428b4e54da1f5f0a25) rozszerzenie: Adreno fp16, [`6fbfa8ab5cf9`](https://github.com/trymirai/uzu/commit/6fbfa8ab5cf97dbf5dc7e1d604bf3248a8ebc789) strojenie: kafelki według zajętości rdzeni, [`439ea816f343`](https://github.com/trymirai/uzu/commit/439ea816f343e7e923c61a55d0c6d5700d3d60e5) strojenie: batched GEMV int8, [`dbdb823cee65`](https://github.com/trymirai/uzu/commit/dbdb823cee6532799abe1cd49b5cbe26a7934c37) poprawka: emulowany bf16 na PowerVR, [`76e4a934374d`](https://github.com/trymirai/uzu/commit/76e4a934374dbe09bdadddfd1f2269a7c2529466) fused MoE, [`fae990aa9557`](https://github.com/trymirai/uzu/commit/fae990aa9557e72efc6f0cbc2d1e3fa1fe59ae44) strojenie: grupowane MoE i redukcja motylkowa |
| PR | [#1178](https://github.com/trymirai/uzu/pull/1178), [#1179](https://github.com/trymirai/uzu/pull/1179), [#1181](https://github.com/trymirai/uzu/pull/1181), [#1184](https://github.com/trymirai/uzu/pull/1184), [#1185](https://github.com/trymirai/uzu/pull/1185), [#1296](https://github.com/trymirai/uzu/pull/1296), [#1297](https://github.com/trymirai/uzu/pull/1297), [#1299](https://github.com/trymirai/uzu/pull/1299), [#1300](https://github.com/trymirai/uzu/pull/1300), [#1337](https://github.com/trymirai/uzu/pull/1337), [#1346](https://github.com/trymirai/uzu/pull/1346), [#1357](https://github.com/trymirai/uzu/pull/1357), [#1367](https://github.com/trymirai/uzu/pull/1367), [#1413](https://github.com/trymirai/uzu/pull/1413) |
| unpolar | **brak**: unpolar nie używa Vulkana (iOS liczy na CPU, Mac na natywnym Metalu); algorytmiczny rdzeń, iloczyny int8 aktywacji i wag, jest na CPU w llama.cpp jako Q8_0 × Q8_0 (karta O07) i nie wymaga tych shaderów |

**Problem.** Poza Apple (Linux, Windows, Android) uzu potrzebuje ścieżki GPU. GPU z Vulkanem różnią się tym, co mają: cooperative matrix (rozszerzenie Vulkana dające mnożenie macierzy na poziomie subgroup, czyli dostęp do tensor cores) dla bf16, tylko dla fp16 albo wcale; iloczyn skalarny int8 lub jego brak; subgroup 32 albo 64; rozszerzenia producenta (Qualcomm). Jeden kernel na format nie będzie szybki wszędzie, więc wybór kernela musi zależeć od kształtu i możliwości urządzenia.

**Mechanizm.**

1. Kernele w Slangu (język shaderów kompilowany do SPIR-V; 111 plików `.slang` w `backends/vulkan` w HEAD), kompilowane przy budowaniu, z generowanymi bindingami Rust i adnotacjami `[[Variants]]`, `[[Specialize]]`, `[[Precondition(...)]]`, `[[RequiredSubgroupSize]]`. Bufory są adresowane przez device address, argumenty idą w push constants (do 256 bajtów). Toolchain Slang pochodzi z nieukończonego backendu WebGPU (PR #380).
2. `VkMatmulPlan::baseline` (`kernel/matmul/plan.rs`) wybiera ścieżkę:
   - `GemvInt8`: aktywacje BF16, m ≤ 8, sprzętowy iloczyn 4 × 8 bitów. Aktywacje są kwantyzowane do int8 per grupa, kody wag U4/U8 mnożone przez `udot_u8x4`. Iloczyn ze znakiem na sprzęcie bez znaku daje XOR 0x80 (`biased_activations` zwraca przy tym sumę do korekty), a wynik składa `fma(activation_scale * weight_scale, dot, sum)` plus człon sumy grupy dla zero-pointów;
   - `Gemv` (float) dla m ≤ 8 i wierszy zbieranych (gathered);
   - `GemmTensor`: `CoopMat` 16 × 16 BF16 × BF16 → F32, od #1297 także FP16 (`GemmTensorFp16` konwertuje bf16 na fp16 przy kopiowaniu do pamięci współdzielonej);
   - `GemmInt8` na int8 cooperative matrix przy subgroup 32: opcja `element_fold` wymaga coopmat int8 16 × 16 × 32 i operacji per element z `VK_NV_cooperative_matrix2`; `row_block` 16/32/64, `stage_depth` 64/128, prefetch 1/4 i split-K liczony z liczby kafelków wobec `gpu_core_count`. Urządzenia tylko z iloczynem bez znaku liczą A8 na GEMV przy każdym m;
   - `Gemm`: skalarny fallback na simdgroup MMA.
   Kwantyzowane wagi dla kerneli A8 są przy ładowaniu przekładane w kafelki kodów 32 × 128 (`GemmBLayout::Tiled`).
3. Warianty pod sterowniki. #1296: każdy kernel zapisujący bf16 jest kompilowany dwa razy, z emulacją (`asfloat(bits << 16)`, ręczne zaokrąglanie do najbliższej parzystej) i z `SPV_KHR_bfloat16`; wersja natywna jest wyłączona dla `QUALCOMM_PROPRIETARY` („This driver's shader compiler rejects or miscompiles SPV_KHR_bfloat16 code”), a od #1357 też dla PowerVR. #1299 i #1300: na Adreno `VK_QCOM_cooperative_matrix_conversion` buduje macierze wprost z rejestrów wave64 („without staging through shared memory”), wagi idą w układ `Tiled64`, a `GemvInt8Qcom` obsługuje M = 1..2.
4. Strojenie. #1337: `tensor_tiling` przegląda kafelki od największego i bierze pierwszy, przy którym liczba kafelków jest co najmniej równa liczbie rdzeni GPU; skalarne kafelki spadają do 32 × 32 × 32, gdy większe zostawiłyby rdzenie bez pracy. Przykład z tej reguły: przy m = 64, n = 4096 i 48 rdzeniach kafelek 64 × 128 daje 32 kafelki, a 32 × 64 daje 128, więc planner bierze 32 × 64. #1346: przy GEMM z `element_fold` na `GemvInt8` zostaje tylko m == 1 („The GEMV's int8 dot products, not DRAM, bound it from 2 rows; only the element-fold GEMM is faster there.”).
5. Reszta modelu: attention z Q i K jako kodami int8 (#1184), chunked prefill GDN od 256 tokenów ([T5](#t5-chunked-prefill-gated-deltanet-w-postaci-wyut-na-jednostkach-macierzowych)), MoE ([T54](#t54-moe-od-dwuprzebiegowego-matmul-ekspertów-do-jednego-persistent-kernela-warstwy)) i QSA ([T49](#t49-qsa-rzadka-attention-blokowa-z-indekserem-i-top-k-bloków)).

**Efekt.**

- Komentarz w kodzie z #1413 (RTX 4090): „Grouped work is faster from about a quarter as many rows as experts (4090, 257 experts with 9 active).”
- Poza tym opisy PR są puste i nie podają pomiarów. README z PR #1192: „The Vulkan backend is experimental: it does not yet match the quality and stability of the Metal backend.”

**Koszty i ograniczenia.** Backend jest eksperymentalny i obrasta wyjątkami dla sterowników. Interpretacja: konwersja bf16 na fp16 traci zakres (maksimum fp16 to 65504), więc aktywacje spoza niego się przepełnią. Ścieżki A8 dodają przebieg kwantyzacji aktywacji i zmieniają numerykę; ścieżka fp16 na Adreno trzyma dodatkową kopię gęstych wag. Wagi 2-bitowe nie mają GEMM bf16 („with bf16 activations every batch runs on the GEMV”).

**Jak przenieść do innych silników.** Planować według flag możliwości urządzenia, nie nazw układów; na sprzęcie tylko z iloczynem bez znaku przesuwać int8 o 128 i odejmować poprawkę z sumy; wybierać kafelek tak, żeby kafelków było co najmniej tyle, ile rdzeni. llama.cpp ma własny backend Vulkan z coopmat1 i coopmat2 oraz mat-vec na iloczynach int8 ([raport llama.cpp, T59](ggml-org--llama.cpp.md#t59-backend-vulkan-shadery-spir-v-bariery-zamiast-pełnej-synchronizacji-fuzje-i-mat-vec-na-iloczynach-int8), [T60](ggml-org--llama.cpp.md#t60-vulkan-cooperative-matrix-coopmat1-i-coopmat2-dla-mnożeń-i-flashattention)).

**Przydatność dla unpolar.** Brak. unpolar liczy na CPU (iOS) i w natywnym Metalu (Mac); Vulkan dociera do Apple tylko przez MoltenVK. Algorytm ścieżek A8, czyli aktywacje kwantyzowane do int8 per grupa i iloczyn int8 × int8 ze skalami, już działa na CPU w llama.cpp jako iloczyn Q8_0 × Q8_0 ([raport llama.cpp, T14](ggml-org--llama.cpp.md#t14-instrukcje-int8-na-arm-sdot-smmla-i8mm-i-sve-w-iloczynach-skalarnych)). Przeniesienie prefillu na tę ścieżkę zamiast dekwantyzacji do F32 dla Accelerate to karta O07, do której te shadery nic nie wnoszą.

### T59. Runtime Vulkan: polityka pamięci, pipeline cache, timeline semaphore i dzielenie pracy pod watchdog

![T59: Runtime Vulkan: polityka pamięci, pipeline cache, timeline semaphore i dzielenie pracy pod watchdog](trymirai--uzu/t59.svg)

| | |
| --- | --- |
| Kategoria | `hardware-backends` |
| Commity | [`b49c861bdff2`](https://github.com/trymirai/uzu/commit/b49c861bdff2e19f1a10b3401e98832f36890872) wprowadzenie: wybór urządzenia i flagi możliwości, [`a37877651aa4`](https://github.com/trymirai/uzu/commit/a37877651aa4030bf2381a37de94c575d3428380) polityka pamięci, recykling command pooli i trwały pipeline cache, [`1586df16125b`](https://github.com/trymirai/uzu/commit/1586df16125b115ed1d0750a63ba6ff9c22d700f) rozszerzenie: Android i jawne wymagania urządzenia, [`e4b40ba88cc6`](https://github.com/trymirai/uzu/commit/e4b40ba88cc66d3633213448f7918abffd4212df) timeline semaphore, plasterki pod watchdog i budżet stagingu, [`c2cc3240ff13`](https://github.com/trymirai/uzu/commit/c2cc3240ff1375d3a7b3fdbfca8c714ce5500af7) poprawka: kończenie partii pojedynczo |
| PR | [#1139](https://github.com/trymirai/uzu/pull/1139), [#1159](https://github.com/trymirai/uzu/pull/1159), [#1288](https://github.com/trymirai/uzu/pull/1288), [#1320](https://github.com/trymirai/uzu/pull/1320), [#1366](https://github.com/trymirai/uzu/pull/1366) |
| unpolar | **brak**: to runtime Vulkana dla Linuksa, Windowsa i Androida; unpolar liczy na CPU (iOS) i w Metalu (Mac), a problem watchdoga dotyczy długich submitów GPU |

**Problem.** Vulkan zostawia aplikacji pamięć, synchronizację, kompilację pipeline'ów i wysyłanie pracy. Konkretne ryzyka: na GPU dyskretnym alokacja może po cichu trafić do RAM-u systemu i być czytana przez PCIe; pipeline'y kompilowane od nowa w każdym kroku lub procesie; jeden długi submit przekraczający watchdog systemu (limit czasu pracy GPU: 2 s w WDDM na Windowsie, DRM na Linuksie i KGSL na Androidzie), po którym sterownik resetuje urządzenie.

**Mechanizm.**

1. [#1139](https://github.com/trymirai/uzu/pull/1139): wybór urządzenia dyskretne > zintegrowane > wirtualne > CPU; liczba rdzeni GPU z `VK_NV_shader_sm_builtins`, `VK_AMD_shader_core_properties2` albo `VK_ARM_shader_core_builtins`, plus flagi możliwości, z których korzysta planner matmul ([T58](#t58-backend-vulkan-kernele-slang-planner-matmul-i-cooperative-matrix-int8-oraz-fp16)).
2. [#1159](https://github.com/trymirai/uzu/pull/1159): na GPU dyskretnym alokacje mają `WITHIN_BUDGET` i wymagane `DEVICE_LOCAL` („Fail instead of spilling into system memory, which a discrete GPU reads over PCIe”). Przy `ERROR_OUT_OF_DEVICE_MEMORY` runtime czeka na wysłaną pracę i próbuje raz jeszcze („Work that is still executing may hold the memory this allocation needs”). Command poole (jeden command buffer i fence, `TRANSIENT`) wracają do `idle_pools`. `VkPipelineCache` jest czytany z pliku i zapisywany do niego; skompilowane pipeline'y żyją tyle co kontekst jako `Arc` (wcześniej `Weak`), bo „kernels are created per step, and pipelines must not be compiled again”. Plik cache jest przepisywany przez plik tymczasowy i rename tylko wtedy, gdy doszły nowe pipeline'y i rozmiar cache sterownika się zmienił. W HEAD na Linuksie i Androidzie zintegrowane GPU najpierw próbują podprzydziału z istniejących bloków VMA (`NEVER_ALLOCATE`), a nowy blok dostają tylko wtedy, gdy w systemie zostaje rezerwa 1 GiB (`SYSTEM_MEMORY_RESERVE`).
3. [#1288](https://github.com/trymirai/uzu/pull/1288): jawna lista wymaganych funkcji i limitów z nazwanym powodem odrzucenia (`VkDeviceRejection`): int8/int16 w shaderach, 8- i 16-bitowy storage, `shaderFloat16`, zaokrąglanie RTE, operacje subgroup, `maxComputeWorkGroupInvocations` ≥ 1024, pamięć współdzielona ≥ 32 KiB. Redukcja w workgroup liczy subgroups z `THREADS`, bo niektóre sterowniki zgłaszają ich liczbę jako 1 („which some drivers report as 1 for large workgroups”).
4. [#1320](https://github.com/trymirai/uzu/pull/1320) (HEAD `command_buffer/command_buffer.rs`, `queue.rs`): jeden timeline semaphore (semafor z rosnącym licznikiem zamiast osobnego fence na submit). Command buffer jest cięty na plasterki, każdy wysyłany osobnym `vkQueueSubmit2`, który sygnalizuje kolejną wartość licznika. Plasterek się zamyka przy 2048 dispatchach (`SLICE_MAX_DISPATCHES`), 32 GiB dotkniętych bajtów na GPU dyskretnym lub 8 GiB na zintegrowanym, albo przy budżecie FLOP na rdzeń (`16_000_000_000` dla kerneli skalarnych, `128_000_000_000` dla tensorowych, 16 rdzeni, gdy sterownik ich nie podaje); kernele zgłaszają pracę przez `declare_work(flops)`. Komentarz: „Orthogonal 3D slice budgets keep every `vkQueueSubmit2` well under OS GPU watchdogs (2s WDDM / DRM / KGSL)”. Bariery stosują tę samą regułę nakładania się zakresów co Metal 4 ([T15](#t15-własne-bindingi-metal-i-model-poleceń-metal-4-command-buffers-argument-tables-i-residency-sets)). Bufory uploadu są bez kopii, gdy VMA da zmapowaną pamięć device-local („zero-copy on UMA/ReBAR”); w przeciwnym razie idą przez staging z budżetem kolejki (`wait_for_staging_budget`, `STAGING_BUDGET` = 64 MiB). Stałe trafiają do stron po 64 KiB.
5. [#1366](https://github.com/trymirai/uzu/pull/1366): wątek kończący najpierw zbierał wszystkie kolejne partie i czekał na wartość licznika ostatniej; teraz czeka na każdą po kolei, „so a batch completes as soon as the GPU finishes it”.

**Efekt.** Commity i PR nie podają pomiarów.

**Koszty i ograniczenia.** Budżety plasterków to stałe w kodzie, a nie wynik pomiaru na urządzeniu. Każda granica plasterka to dodatkowa bariera i submit. `WITHIN_BUDGET` zamienia powolny spill na błąd alokacji, więc model musi się zmieścić w VRAM. Budżet stagingu spowalnia ładowanie na GPU dyskretnych. Interpretacja: #1366 skraca czas, po którym host widzi skończoną partię, co ma znaczenie przy decode z pipeliningiem.

**Jak przenieść do innych silników.** Długi prefill dzielić na submity z budżetem dispatchy, bajtów i FLOP, a nie tylko liczby węzłów; synchronizować przez timeline semaphore; trzymać `VkPipelineCache` w pliku zapisywanym atomowo; na GPU dyskretnym wybierać błąd zamiast spillu przez PCIe. llama.cpp wysyła graf Vulkana porcjami po ok. 200 GFLOP i co najmniej co 100 węzłów ([raport llama.cpp, T59](ggml-org--llama.cpp.md#t59-backend-vulkan-shadery-spir-v-bariery-zamiast-pełnej-synchronizacji-fuzje-i-mat-vec-na-iloczynach-int8)).

**Przydatność dla unpolar.** Brak. unpolar nie uruchamia Vulkana: iOS liczy na CPU, Mac w natywnym Metalu, a Vulkan na Apple to tylko MoltenVK. Watchdog dotyczy submitów GPU trwających sekundy; prefill elementu na Macu to jeden graf Metal modelu 0,8B. Interpretacja: jedyny ogólny pomysł, trwały cache skompilowanych pipeline'ów między procesami, ma na Macu odpowiednik w cache shaderów Metal i w krokach z [raportu llama.cpp, T56](ggml-org--llama.cpp.md#t56-biblioteka-shaderów-metal-kompilacja-przy-starcie-i-pipeliney-przy-pierwszym-użyciu) dla karty O13.

## Ślepe zaułki i regresje

- **Tablice strojenia według nazwy urządzenia.** [`6b52bd69dd7a`](https://github.com/trymirai/uzu/commit/6b52bd69dd7a2dd1e425db270ec150b29b4b60b6) ([#529](https://github.com/trymirai/uzu/pull/529)) wprowadził poziomy GPU (`DeviceTier`) z tablicami kafelków GEMV dopasowanymi do pomiarów na siedmiu maszynach: „e2e: gemma4-e2b-4bit +1.3..2.0% per chip, qwen3.5-4B +6.2%, Llama-3.2-1B bf16 +22.9% (M5 Max); no regressions”. [`8be3a99dae06`](https://github.com/trymirai/uzu/commit/8be3a99dae0622b678928fe7cd42cc8ef67343aa) ([#731](https://github.com/trymirai/uzu/pull/731)) przerobił je na `DeviceProfile`. Parser nazw chipów nie rozpoznawał iPhone'ów i wymagał poprawki ([`74cd612b8586`](https://github.com/trymirai/uzu/commit/74cd612b8586a291142c3f3fd8da5e3fa67c8859), [#780](https://github.com/trymirai/uzu/pull/780), 2026-08-29: „Fotfix for running on iPhones”), a trzy dni później [`344b78031b23`](https://github.com/trymirai/uzu/commit/344b78031b239111c2a3937107ad334c0893c0f7) ([#779](https://github.com/trymirai/uzu/pull/779)) usunął profile: „A proper replacement of the device profile but needs rebenchmarking”. [`ea52b58792fe`](https://github.com/trymirai/uzu/commit/ea52b58792fe406ddf5af7f93ab64a98f42b88be) zostawił wybór kafelka GEMM tylko według rozmiaru batcha. Lekcja: tablice przypięte do nazw urządzeń psują się na nowym sprzęcie; uzu wybrało reguły z kształtu, liczby rdzeni i flagi MXU ([T39. Strojenie per urządzenie: od DeviceTier i DeviceProfile do reguł z liczby rdzeni i flagi MXU](#t39-strojenie-per-urządzenie-od-devicetier-i-deviceprofile-do-reguł-z-liczby-rdzeni-i-flagi-mxu)).
- **MXFP4 wycofany tego samego dnia.** [`49ce0ceeb652`](https://github.com/trymirai/uzu/commit/49ce0ceeb65284d1ad69949e4eb77a226c3597bc) ([#769](https://github.com/trymirai/uzu/pull/769)) dodał MXFP4 jako format wag z implementacją tylko na CPU; [`d0699c22ccfa`](https://github.com/trymirai/uzu/commit/d0699c22ccfaf4164493ecb17f690bb16f6d2ad5) ([#804](https://github.com/trymirai/uzu/pull/804)) go wycofał bez podania powodu. Formaty microfloat wróciły później tylko dla ekspertów MoE ([T54. MoE: od dwuprzebiegowego matmul ekspertów do jednego persistent kernela warstwy](#t54-moe-od-dwuprzebiegowego-matmul-ekspertów-do-jednego-persistent-kernela-warstwy)).
- **Kompilator Metal 4 wycofany.** [`d4e7d6478152`](https://github.com/trymirai/uzu/commit/d4e7d6478152bef51b4e644c0fe8d9523d92026b) ([#896](https://github.com/trymirai/uzu/pull/896)) tworzył pipeline'y przez `MTL4Compiler`; [`401d4d9e30ed`](https://github.com/trymirai/uzu/commit/401d4d9e30ed32d4be4b84a1fb3ba63d1c3877bf) ([#931](https://github.com/trymirai/uzu/pull/931)) cofnął zmianę: „It appears to break apple's broken profiling even more than it already is”. Pomiaru zysku nie było, więc działające profilowanie wygrało ([T37. Rozmiar metallib i czas budowania: przycinanie wariantów, kompresja i sharding](#t37-rozmiar-metallib-i-czas-budowania-przycinanie-wariantów-kompresja-i-sharding)).
- **Znaczniki czasu GPU w każdym bloku.** [`8ad7fa4c3b80`](https://github.com/trymirai/uzu/commit/8ad7fa4c3b804956ae95c77370239794bca45576) dodał zakresy czasu GPU w 58 plikach i został wycofany tego samego dnia przez [`4e7004b6ebdd`](https://github.com/trymirai/uzu/commit/4e7004b6ebdd019235d9b00fe208b291cfe7f817) ([#912](https://github.com/trymirai/uzu/pull/912)); dwanaście dni później [`c812cf9bae50`](https://github.com/trymirai/uzu/commit/c812cf9bae500f261b38de6e36beedf236ae9d6d) dodał osobny rejestrator zagnieżdżonych zakresów (`timestamp_recorder.rs`), włączany per command buffer.
- **Rozgrzewka trzy razy przepisana.** Przebiegi na pusto usunął [`4dfd4df11c7e`](https://github.com/trymirai/uzu/commit/4dfd4df11c7ebf9b22eabea50c37384d1055f9f9) ([#252](https://github.com/trymirai/uzu/pull/252)), preheat wariantów kerneli zawęził [`2a8ef0255e7d`](https://github.com/trymirai/uzu/commit/2a8ef0255e7d4a0f6ba6147e902fa5300d31e797) ([#510](https://github.com/trymirai/uzu/pull/510)), dzień później zastąpiła go krótka sesja rozgrzewkowa ([`f0c3f4d45fcd`](https://github.com/trymirai/uzu/commit/f0c3f4d45fcda4419ad6c5fbcda2896d88bcc902), [#521](https://github.com/trymirai/uzu/pull/521)), a w HEAD rozgrzewki nie ma ([T38. Rozgrzewka przy ładowaniu: przebiegi na pusto, preheat kerneli i krótka sesja rozgrzewkowa](#t38-rozgrzewka-przy-ładowaniu-przebiegi-na-pusto-preheat-kerneli-i-krótka-sesja-rozgrzewkowa)).
- **Warstwa Mamba2 i jej forma macierzowa.** [`8b4704c61606`](https://github.com/trymirai/uzu/commit/8b4704c61606a32c92f1c96b0272f62b3d0bb1ec) ([#47](https://github.com/trymirai/uzu/pull/47)) dodał prefill SSD jako szeregowy skan; bullety commita zapisują próbę formy macierzowej: „matrix prefill wip”, „matrix prefill by default”, „back to single pass by default”, „removed matrix method”. Całą warstwę usunął [`3602af9b09e5`](https://github.com/trymirai/uzu/commit/3602af9b09e596ba69471130ecad25f69c4a8c27) ([#957](https://github.com/trymirai/uzu/pull/957)). Ta sama idea, chunked prefill liniowej attention na mnożeniach macierzy, zadziałała rok później dla Gated DeltaNet, ale tylko na MXU M5 i od 96 tokenów ([T5. Chunked prefill Gated DeltaNet w postaci WY/UT na jednostkach macierzowych](#t5-chunked-prefill-gated-deltanet-w-postaci-wyut-na-jednostkach-macierzowych)).
- **Statystyczne speculatory na CPU.** Hashtable n-gramów i prompt lookup zniknęły przy podłączeniu speculatora DFlash ([`762cba252694`](https://github.com/trymirai/uzu/commit/762cba25269434dbf58c0834231fa28092c1ac2b), [#640](https://github.com/trymirai/uzu/pull/640)); PR nie podaje powodu wydajnościowego: „A bit of kimi used to clean up dflash code, but overall heavily slop-negative” ([T8. DFlash: blokowy drafter i obcięcie jego prefillu oraz readoutu](#t8-dflash-blokowy-drafter-i-obcięcie-jego-prefillu-oraz-readoutu)).
- **MoE trzy razy od nowa.** Pierwsza generacja z 2025 roku została usunięta w [`3a11b5d10f15`](https://github.com/trymirai/uzu/commit/3a11b5d10f1561ab430bbd9659e1b13597bc23c2) ([#886](https://github.com/trymirai/uzu/pull/886), „Burn MoE”), druga w [`a6aec1562689`](https://github.com/trymirai/uzu/commit/a6aec1562689ced7ca6c4446551f60c20ff1492e) ([#1267](https://github.com/trymirai/uzu/pull/1267)), a obecna wersja to jeden persistent kernel na warstwę ([`7c084b0a9081`](https://github.com/trymirai/uzu/commit/7c084b0a90817ecb18100cacf777699e0a1cd46c), [#1272](https://github.com/trymirai/uzu/pull/1272), [T54. MoE: od dwuprzebiegowego matmul ekspertów do jednego persistent kernela warstwy](#t54-moe-od-dwuprzebiegowego-matmul-ekspertów-do-jednego-persistent-kernela-warstwy)). Żaden z tych commitów nie podaje pomiarów.
- **Usunięte ścieżki kerneli.** Fused MLP (up i aktywacja w jednym kernelu) usunął [`daaa4852e4cf`](https://github.com/trymirai/uzu/commit/daaa4852e4cfa024c685742b9ef196b40b8368fc) ([#192](https://github.com/trymirai/uzu/pull/192)) bez podanego powodu ([T41. Projekcje scalone w jeden GEMM i wycofanie fused MLP](#t41-projekcje-scalone-w-jeden-gemm-i-wycofanie-fused-mlp)). Dwuprzebiegowy kernel attention dla decode zniknął przy konsolidacji kerneli przed M5 ([`0b2a36633670`](https://github.com/trymirai/uzu/commit/0b2a3663367002625a488c0f7dba3529d51c18ee), [T6. Grupowany kernel attention z fuzją GQA dla krótkich sufiksów](#t6-grupowany-kernel-attention-z-fuzją-gqa-dla-krótkich-sufiksów)). Tryb „relaxed” mnożenia na MXU z [`3a4ff207c453`](https://github.com/trymirai/uzu/commit/3a4ff207c453578ca935c536f8715339e104aff9) ([#564](https://github.com/trymirai/uzu/pull/564)) usunął [`6c4fa4f04e83`](https://github.com/trymirai/uzu/commit/6c4fa4f04e8361a0ec0bf0414ea68b552f9c57f1) ([#905](https://github.com/trymirai/uzu/pull/905)).
- **Regresja: przestój prefillu na M5.** [`e6399cb15b26`](https://github.com/trymirai/uzu/commit/e6399cb15b26c3e6c0050d508344bfc66237bbdc) ([#988](https://github.com/trymirai/uzu/pull/988)): „Remove the model residency set from the sparse queue, avoiding a ~3-second prefill stall on base M5.” ([T17. Rzadkie bufory KV cache: rezerwacja całego kontekstu i mapowanie stron 256 KiB na żądanie](#t17-rzadkie-bufory-kv-cache-rezerwacja-całego-kontekstu-i-mapowanie-stron-256-kib-na-żądanie)).
- **Poprawki precyzji po fuzjach Hadamarda.** Fuzja RHT z epilogami ([T12. Randomized Hadamard Transform: incoherence processing z fuzją w normie, embeddingu i epilogu GEMM](#t12-randomized-hadamard-transform-incoherence-processing-z-fuzją-w-normie-embeddingu-i-epilogu-gemm)) wymagała serii poprawek: bias przed RHT i utrata preferowanego kafelka GEMV ([`72c48b316709`](https://github.com/trymirai/uzu/commit/72c48b316709c0c49a3bb1eee774ff8f00dd26b4), [#874](https://github.com/trymirai/uzu/pull/874)), wynik różny o jeden ulp bf16, bo „the Metal compiler folds it away” ([`3ccf00be5409`](https://github.com/trymirai/uzu/commit/3ccf00be540959b4f425edd26317503969f19ddf), [#913](https://github.com/trymirai/uzu/pull/913)), RHT na akumulatorze zaokrąglonym do bf16 ([`918e5348553b`](https://github.com/trymirai/uzu/commit/918e5348553b266869f05ee5f50eff2513cb2ac1), [#1421](https://github.com/trymirai/uzu/pull/1421)). [`f12a03d142c0`](https://github.com/trymirai/uzu/commit/f12a03d142c072707bad4751f16548a75bcb577b) ([#1425](https://github.com/trymirai/uzu/pull/1425)) ujednolicił epilogi w FP32 („Run Metal Hadamard and bias in FP32. Round once.”) i przy okazji przyspieszył: „W8 prefill, M5 / Pro / Max | −8.2% / −7.1% / −7.8%”, ale „Large W4 ScaleBias, M5 Max | +5.2–5.6%”.
- **WebGPU.** Runtime WebGPU nie dostał działającej ścieżki obliczeń; zostało po nim narzędzie Slang, którego używa Vulkan ([T58. Backend Vulkan: kernele Slang, planner matmul i cooperative matrix int8 oraz fp16](#t58-backend-vulkan-kernele-slang-planner-matmul-i-cooperative-matrix-int8-oraz-fp16)).

## Lekcje dla innych silników

1. **Chunked prefill liniowej attention opłaca się tam, gdzie są szybkie mnożenia macierzy.** uzu liczy Gated DeltaNet w postaci WY/UT tylko na MXU i od 96 tokenów; poniżej progu wygrywa kernel szeregowy ([T5. Chunked prefill Gated DeltaNet w postaci WY/UT na jednostkach macierzowych](#t5-chunked-prefill-gated-deltanet-w-postaci-wyut-na-jednostkach-macierzowych), [T20. Rekurencja Gated DeltaNet ze stanem w rejestrach: prefill token po tokenie i fused krok decode](#t20-rekurencja-gated-deltanet-ze-stanem-w-rejestrach-prefill-token-po-tokenie-i-fused-krok-decode)). Dotyczy silników lokalnych i mobilnych z modelami hybrydowymi (Qwen3.5, Qwen3-Next); na CPU próg trzeba zmierzyć od nowa.
2. **Jeden szablon GEMM zamiast rodziny kerneli.** Prolog wag (dekwantyzacja, RHT, przepakowanie), rdzeń MMA i transformacja wyjścia (skala, bias, bramka, soft-cap) składane przez function constants dają jedną ścieżkę do strojenia i mniejszy metallib ([T1. Jeden kernel GEMM: prolog wag, rdzeń MMA i transformacja wyjścia](#t1-jeden-kernel-gemm-prolog-wag-rdzeń-mma-i-transformacja-wyjścia), [T36. Specjalizacja kerneli przez function constants w DSL kerneli](#t36-specjalizacja-kerneli-przez-function-constants-w-dsl-kerneli), [T37. Rozmiar metallib i czas budowania: przycinanie wariantów, kompresja i sharding](#t37-rozmiar-metallib-i-czas-budowania-przycinanie-wariantów-kompresja-i-sharding)). Dotyczy silników z własnymi kernelami GPU.
3. **Reguły z kształtu i liczby rdzeni zamiast tablic per urządzenie.** Tablice dawały do +22,9% e2e, ale przestały działać na iPhone'ach i zostały usunięte ([T39. Strojenie per urządzenie: od DeviceTier i DeviceProfile do reguł z liczby rdzeni i flagi MXU](#t39-strojenie-per-urządzenie-od-devicetier-i-deviceprofile-do-reguł-z-liczby-rdzeni-i-flagi-mxu)). Dotyczy każdego silnika na wielu generacjach sprzętu Apple.
4. **Format kwantyzacji projektowany razem z kernelem.** Obrót Hadamarda w normach i epilogach, kody ze znakiem po XOR przy ładowaniu, iloczyny int8 × int8 tam, gdzie sprzęt je ma (MXU A19 i M5), oraz parametry zapisane w układzie natywnym dla kerneli ([T12. Randomized Hadamard Transform: incoherence processing z fuzją w normie, embeddingu i epilogu GEMM](#t12-randomized-hadamard-transform-incoherence-processing-z-fuzją-w-normie-embeddingu-i-epilogu-gemm), [T14. Kwantyzacja aktywacji do int8 (A8W8, A8W4) i iloczyny int8 na MXU](#t14-kwantyzacja-aktywacji-do-int8-a8w8-a8w4-i-iloczyny-int8-na-mxu), [T35. Format modelu 0.17.0: parametry kwantyzacji zapisane w układzie natywnym dla kerneli](#t35-format-modelu-0170-parametry-kwantyzacji-zapisane-w-układzie-natywnym-dla-kerneli)). Dotyczy silników, które kontrolują własny format modeli; uwaga na precyzję epilogów (sekcja wyżej).
5. **Klasyfikacja bez generowania.** Jeden przebieg i readout tylko dla kodów odpowiedzi ([T18. Decision models: klasyfikacja w jednym przebiegu z readoutem tylko dla kodów odpowiedzi](#t18-decision-models-klasyfikacja-w-jednym-przebiegu-z-readoutem-tylko-dla-kodów-odpowiedzi)), najlepiej z kopią stanu wspólnego tekstu między pytaniami, której uzu nie ma ([T24. Reużycie KV między zapytaniami: snapshot stałego prefiksu, kolejne tury i prefiks tekstu](#t24-reużycie-kv-między-zapytaniami-snapshot-stałego-prefiksu-kolejne-tury-i-prefiks-tekstu)). Dotyczy silników lokalnych, które służą jako klasyfikator.
6. **Spekulacja bez przerw na CPU.** Drzewo draftów budowane i linearyzowane na GPU, weryfikacja całego drzewa w jednym przebiegu i stan rekurencyjny prowadzony po zaakceptowanej ścieżce ([T10. Budowa drzewa draftów na GPU bez przerwy na CPU między drafterem a weryfikatorem](#t10-budowa-drzewa-draftów-na-gpu-bez-przerwy-na-cpu-między-drafterem-a-weryfikatorem), [T7. Weryfikacja drzewa draftów w jednym przebiegu modelu docelowego](#t7-weryfikacja-drzewa-draftów-w-jednym-przebiegu-modelu-docelowego), [T23. Stan rekurencyjny w drzewie draftów: weryfikacja GDN z maską przodków, StateAdvance i ShortConv](#t23-stan-rekurencyjny-w-drzewie-draftów-weryfikacja-gdn-z-maską-przodków-stateadvance-i-shortconv)). Dotyczy silników z generowaniem przy batchu 1.
7. **Pamięć mobilna: nie płacić za strony, których nikt nie dotknie.** Rzadkie bufory KV mapowane stronami, bufory bez zerowania i alokator z aliasowaniem po czasie życia ([T17. Rzadkie bufory KV cache: rezerwacja całego kontekstu i mapowanie stron 256 KiB na żądanie](#t17-rzadkie-bufory-kv-cache-rezerwacja-całego-kontekstu-i-mapowanie-stron-256-kib-na-żądanie), [T42. Bufory scratch i tablice wag bez zerowania](#t42-bufory-scratch-i-tablice-wag-bez-zerowania), [T16. Alokator pamięci GPU: pule per command buffer, aliasowanie po czasie życia i śledzenie zależności zakresów](#t16-alokator-pamięci-gpu-pule-per-command-buffer-aliasowanie-po-czasie-życia-i-śledzenie-zależności-zakresów)). Dotyczy silników na telefonach, gdzie licznik pamięci procesu liczy tylko dotknięte strony.

## Metodologia i ograniczenia

- Historia główna (`git log --first-parent`) do HEAD [`ae8c876aa18b`](https://github.com/trymirai/uzu/commit/ae8c876aa18baf8b2d1d58aa95ef4cdd2b60abce) z 2026-12-10; jednostką jest commit squash albo zmergowany pull request.
- Pominięte automatycznie: 79 commitów zmieniających tylko docs, CI lub testy. Pozostałe 1035 przejrzane po opisie i katalogach; 373 uznane za związane z wydajnością.
- Przeczytane w całości (diff i opis PR): 324 z 373 kandydatów; pozostałe 49 przejrzane w skrócie (opis commita i PR, lista plików, fragment diffu). Każdy kandydat jest przypisany w notatkach do techniki albo do listy zmian bez wpływu na wydajność; te drugie nie trafiły do tabeli niżej, chyba że cytuje je technika.
- Kod silnika trafił do repozytorium jednym commitem [`76a04421d803`](https://github.com/trymirai/uzu/commit/76a04421d803b1850031579102e8e42a8e6729f2) (2025-07-05, 155 plików); wcześniejsza historia nie jest publiczna, więc optymalizacje pierwotnej wersji (hybryda z MPSGraph) opisuje tylko jej stan w tym commicie.
- Pomiary pochodzą z commitów i PR-ów; wiele z nich nie podaje sprzętu ani modelu, a część modeli w tabelach PR to wewnętrzne nazwy Mirai (np. „Qwen3.8-27B-M”), cytowane dosłownie. Autor analizy żadnego pomiaru nie powtórzył. Pomiarów na Vulkanie i na CPU w historii praktycznie nie ma.
- Narzędzia pomiarowe (znaczniki czasu GPU, Perfetto, benchmarki, metryki pamięci) są w tabeli niżej bez przypisanej techniki.
- Oceny dla unpolar opierają się na profilu projektu z 2026-12-06 (repozytorium `et/unpolar/unpolar-architecture`, commit `555d3a9`); unpolar działa na llama.cpp b12110, więc „przeniesienie” oznacza port idei do llama.cpp albo `BasalRuntime`.

## Wszystkie commity związane z wydajnością

| Data | Commit | Kategoria | Opis (z commita) | Technika |
| --- | --- | --- | --- | --- |
| 2025-07-05 | [`76a04421d803`](https://github.com/trymirai/uzu/commit/76a04421d803b1850031579102e8e42a8e6729f2) | `hardware-backends` | add sources | T19 |
| 2025-07-28 | [`f92428a04031`](https://github.com/trymirai/uzu/commit/f92428a040316f802c23f69a659e35ed94d48f3c) | `hardware-backends` | Update MPSGraph (#19) | T19 |
| 2025-09-01 | [`12e103b34623`](https://github.com/trymirai/uzu/commit/12e103b346239a46df1b2933899012a3188cc2f6) | `quantization` | Quantized Matmul Kernles (#25) | T3, T19 |
| 2025-09-06 | [`8e823266703b`](https://github.com/trymirai/uzu/commit/8e823266703b66bbd0fa8447c5caf1f691ec20e0) | `quantization` | Quantized matmul fixes (#29) | T3 |
| 2025-09-26 | [`43fb2e91a2c7`](https://github.com/trymirai/uzu/commit/43fb2e91a2c72794fc9d1b91ca921824435c1035) | `cpu-overhead` | Improve API (#33) | T32 |
| 2025-10-16 | [`85f732ed1d7c`](https://github.com/trymirai/uzu/commit/85f732ed1d7c813d08728a7c1e05bba9c47a2b63) | `model-architecture` | MoE (#37) | T54 |
| 2025-10-28 | [`dfb71dc5287e`](https://github.com/trymirai/uzu/commit/dfb71dc5287ec990b274065a29b1ecc0be541b06) | `kv-cache` | Sliding window refactoring (#38) | T46 |
| 2025-11-07 | [`1315ad8df554`](https://github.com/trymirai/uzu/commit/1315ad8df5549145eb0f5b523216c03607c0b374) | `kv-cache` | Context cache mode api (#40) | T24 |
| 2025-11-23 | [`8b4704c61606`](https://github.com/trymirai/uzu/commit/8b4704c61606a32c92f1c96b0272f62b3d0bb1ec) | `attention` | SSM (#47) | — |
| 2025-11-23 | [`b4752bf6c17a`](https://github.com/trymirai/uzu/commit/b4752bf6c17ab1e7d5f9a730d438e4ff69adf471) | `sampling-output` | Small perf improvements to sampling kernels (#46) | T53 |
| 2025-11-25 | [`05b66ff64ab9`](https://github.com/trymirai/uzu/commit/05b66ff64ab9e6fa4643c1ab7080e3432a015558) | `kernels` | manual unrolling + deleted unused code | T4 |
| 2025-11-29 | [`0930977fdbd5`](https://github.com/trymirai/uzu/commit/0930977fdbd58cadef10e79253d7212212172c3b) | `cpu-overhead` | Async decoding (#52) | T11 |
| 2025-12-01 | [`fcfdfa2ba3aa`](https://github.com/trymirai/uzu/commit/fcfdfa2ba3aa3306b71eca6b5ee4a05c8fe28610) | `speculative-decoding` | trie rewrite and guuumbel speculative decoding (#50) | T7, T51 |
| 2025-12-08 | [`eab58be42efd`](https://github.com/trymirai/uzu/commit/eab58be42efd9c1066a1c2ef165ff039b94b8724) | `model-architecture` | Moe improvements | T54 |
| 2025-12-17 | [`9f1f07ea186b`](https://github.com/trymirai/uzu/commit/9f1f07ea186b46b6dff83b674228490691a2d5bf) | `cpu-overhead` | Async decoding for transformers | T11 |
| 2025-12-18 | [`2991720d2258`](https://github.com/trymirai/uzu/commit/2991720d2258c9b3317d0482a1c988d531b881af) | `cpu-overhead` | fix for async on short prompts | T11, T46 |
| 2025-12-30 | [`49101b1ccde0`](https://github.com/trymirai/uzu/commit/49101b1ccde0d0e9e3524ddaa1dd65c1d3aea2e0) | `quantization` | quantized untied support | T57 |
| 2026-01-18 | [`cc8f1240f438`](https://github.com/trymirai/uzu/commit/cc8f1240f438fd0e48a06d86ac22e6bbcd1195dc) | `kernels` | Merge branch 'dev' Release 0.1.7 | T19, T41 |
| 2026-01-19 | [`ea165b72c9be`](https://github.com/trymirai/uzu/commit/ea165b72c9be07bcd08eb7e3e33bacead33ec83a) | `kernels` | added function constants and changed address space | T36 |
| 2026-01-21 | [`1ffb17e9f9bc`](https://github.com/trymirai/uzu/commit/1ffb17e9f9bc18e3fd652ee4b81a649a510a7f99) | `batching-scheduling` | Change prefill_step_size limit | T32 |
| 2026-01-21 | [`b29d47f75954`](https://github.com/trymirai/uzu/commit/b29d47f75954864cfe1bfcdac1511491389df81f) | `quantization` | Quantized gemm perfomance improved (#95) | T3 |
| 2026-01-21 | [`f183797183f5`](https://github.com/trymirai/uzu/commit/f183797183f5b128c0d8e2cefe379189798874ff) | `batching-scheduling` | Expose prefill_step_size for benchmarks | — |
| 2026-01-25 | [`42a6bf8228dc`](https://github.com/trymirai/uzu/commit/42a6bf8228dcac3a9f860c40ff49d9b3572185b7) | `hardware-backends` | Migrate to sovereign metal (#97) | T15 |
| 2026-02-09 | [`548d14416283`](https://github.com/trymirai/uzu/commit/548d14416283237d2ef755b9410eaf710893c8e5) | `kernels` | Merge dev into main (#154) | T36 |
| 2026-02-10 | [`6ba52914d15a`](https://github.com/trymirai/uzu/commit/6ba52914d15aef5c8e408d50789d734189f24bf4) | `speculative-decoding` | Speculative decoding improvements | T23, T30, T51 |
| 2026-02-16 | [`daaa4852e4cf`](https://github.com/trymirai/uzu/commit/daaa4852e4cfa024c685742b9ef196b40b8368fc) | `kernels` | remove mlp fused (#192) | T41 |
| 2026-02-20 | [`10b86ceca51c`](https://github.com/trymirai/uzu/commit/10b86ceca51ca482b7519e2b69eb1713d966357a) | `kernels` | dslify matmul | T1, T2, T36 |
| 2026-02-22 | [`46f237a9340c`](https://github.com/trymirai/uzu/commit/46f237a9340c6bd22b7d250a48186a8fffbf6b6b) | `memory` | Reduce Memory (#216) | T42 |
| 2026-02-26 | [`cd183c2e4ad9`](https://github.com/trymirai/uzu/commit/cd183c2e4ad9de77504bcaa106f2e1ba8ccfc044) | `hardware-backends` | beginnings of the cpu backend (#226) | — |
| 2026-03-02 | [`9e1762dac2ff`](https://github.com/trymirai/uzu/commit/9e1762dac2ff3954415449e24f9cce91379597aa) | `hardware-backends` | Add cpu kernel (#231) | — |
| 2026-03-04 | [`92a57d8d67d0`](https://github.com/trymirai/uzu/commit/92a57d8d67d0ff18e7213c8fe2d933b438e36b97) | `hardware-backends` | CPU token_* and tensor_* kernels (#234) | — |
| 2026-03-06 | [`0a60c50513f0`](https://github.com/trymirai/uzu/commit/0a60c50513f00dbf3673aa73e9eef48d777e8e80) | `hardware-backends` | CPU RMS Norm (#238) | — |
| 2026-03-07 | [`5b13e45860bd`](https://github.com/trymirai/uzu/commit/5b13e45860bd3d486629a1c95b7e446906af661f) | `hardware-backends` | CPU attention (#242) | — |
| 2026-03-07 | [`dc4b5d12f3f3`](https://github.com/trymirai/uzu/commit/dc4b5d12f3f3d62ec2a46e94bd819f26844b413e) | `speculative-decoding` | ngram speculator (#243) | — |
| 2026-03-10 | [`4f233f73bb6b`](https://github.com/trymirai/uzu/commit/4f233f73bb6b51aee5e9c87a539e037a75849bab) | `tooling` | Fix kernel execution time (#245) | — |
| 2026-03-10 | [`fb6f86208046`](https://github.com/trymirai/uzu/commit/fb6f86208046ef4af653868d54907cf62e65abc0) | `hardware-backends` | More cpu kernels (#246) | — |
| 2026-03-12 | [`02311b47b642`](https://github.com/trymirai/uzu/commit/02311b47b64222f6a4551c8bf6faa8faf84864fe) | `hardware-backends` | Cpu matmul (#251) | — |
| 2026-03-12 | [`4dfd4df11c7e`](https://github.com/trymirai/uzu/commit/4dfd4df11c7ebf9b22eabea50c37384d1055f9f9) | `loading-startup` | remove warmup (#252) | T38 |
| 2026-03-13 | [`9e6fe067b2dd`](https://github.com/trymirai/uzu/commit/9e6fe067b2dd34a50141260dbe5cc3109235ce91) | `kernels` | Generalize and parallelize matmul kernel (#253) | T1, T33, T39 |
| 2026-03-14 | [`fff0a55290d0`](https://github.com/trymirai/uzu/commit/fff0a55290d05c2beb21dda48bee38633713bab7) | `kernels` | fix matmul perf | T1, T36 |
| 2026-03-16 | [`77cec2664b2a`](https://github.com/trymirai/uzu/commit/77cec2664b2a884a670d87a2bd5251e66761523d) | `kernels` | Remove Batch and Split-K (#258) | T1, T33 |
| 2026-03-18 | [`ede4975a8811`](https://github.com/trymirai/uzu/commit/ede4975a88110c6af49f0f976157373200802b5f) | `kernels` | Use QuantizationMode as specializable parameter (#267) | T36 |
| 2026-03-21 | [`33fa7019bde6`](https://github.com/trymirai/uzu/commit/33fa7019bde63c081aeb0813ba11e54b96b389c5) | `memory` | basic hazard tracker and memory allocator (#269) | T16 |
| 2026-03-21 | [`e80807a20ee0`](https://github.com/trymirai/uzu/commit/e80807a20ee09a1e24bb6cdfdd84fc8cc4cf9659) | `attention` | Support Gated Attention (#278) | T47 |
| 2026-03-25 | [`d7e5dbf542c6`](https://github.com/trymirai/uzu/commit/d7e5dbf542c611e3e298ebb300b080f1df214872) | `kernels` | optimizations | T4, T43 |
| 2026-03-25 | [`f4a9f85c28c0`](https://github.com/trymirai/uzu/commit/f4a9f85c28c0f46e9fcbf5625ed19d7f68096cae) | `loading-startup` | Models loading optimizations (#282) | T42 |
| 2026-03-26 | [`e818f07b4fff`](https://github.com/trymirai/uzu/commit/e818f07b4fffa7b5de0c2ab603262ffe0cd778c1) | `hardware-backends` | More CPU kernels (#287) | — |
| 2026-03-30 | [`4f1a4a78781e`](https://github.com/trymirai/uzu/commit/4f1a4a78781e57aa85b4f2dfe03e13d56755f34f) | `attention` | remove attention mask (#284) | T45 |
| 2026-04-01 | [`46868622043f`](https://github.com/trymirai/uzu/commit/46868622043fc88c5c48ce3ae51f1c307ef84290) | `hardware-backends` | Short conv cpu kernels (#302) | — |
| 2026-04-01 | [`59446eae7201`](https://github.com/trymirai/uzu/commit/59446eae72015c29858b8417037652b1535b27b7) | `hardware-backends` | MoE cpu kernels (#300) | — |
| 2026-04-01 | [`86b635cfe8f0`](https://github.com/trymirai/uzu/commit/86b635cfe8f069560bc0accff79422f8f68ab240) | `kernels` | tune kernel dispatch threadgroup sizes (#304) | T43 |
| 2026-04-01 | [`98304ccf0a10`](https://github.com/trymirai/uzu/commit/98304ccf0a10d5f2c9eb75352e57ede14bbe76bf) | `attention` | Qwen3.5 (#299) | T20, T21, T22 |
| 2026-04-03 | [`6a537c5ad2c2`](https://github.com/trymirai/uzu/commit/6a537c5ad2c27151bf66200dcb38e75f290cb01a) | `attention` | GQA-aware two-pass attention (#317) | T6 |
| 2026-04-05 | [`971cd98d192e`](https://github.com/trymirai/uzu/commit/971cd98d192e065692e71eddf11146d1256da981) | `hardware-backends` | Ssm cpu kernels (#308) | — |
| 2026-04-06 | [`57f1cdeb3988`](https://github.com/trymirai/uzu/commit/57f1cdeb39889f2da5def5f11c35382217e89aaa) | `kernels` | Fused tensoraddswap+rmsnorm (#320) | T40 |
| 2026-04-06 | [`e6f9e3c48289`](https://github.com/trymirai/uzu/commit/e6f9e3c48289710fac5cff8bfa8057801fbee78e) | `kernels` | Fused tensorcopy+rmsnorm (#319) | T40 |
| 2026-04-07 | [`18af4e4cc24b`](https://github.com/trymirai/uzu/commit/18af4e4cc24b9e822974298b3e1fa399be16654d) | `tooling` | device peak memory api (#322) | — |
| 2026-04-07 | [`23f80fa779ec`](https://github.com/trymirai/uzu/commit/23f80fa779ecb896ab2b6b76197ff53bf19a6dd9) | `tooling` | Infrastructure for kernel benchmarks (#324) | — |
| 2026-04-07 | [`6f6ddaa9787b`](https://github.com/trymirai/uzu/commit/6f6ddaa9787bcefaa36bae4a625b34f0645ccd1a) | `hardware-backends` | Quant matmul cpu kernels (#316) | — |
| 2026-04-07 | [`c6d1c8232a47`](https://github.com/trymirai/uzu/commit/c6d1c8232a47667f94334e8e87ba3aa25debdb55) | `kernels` | rmsnorm simplification (also makes it faster) (#327) | T36, T40 |
| 2026-04-08 | [`2dcf728054ef`](https://github.com/trymirai/uzu/commit/2dcf728054ef177a91d49bcd25f01aa7e56971a0) | `tooling` | perf benchmarks ios support (#331) | — |
| 2026-04-08 | [`bb72fd42e321`](https://github.com/trymirai/uzu/commit/bb72fd42e32190e015f3b63180a3128704281644) | `kernels` | mpp | T2 |
| 2026-04-08 | [`d96d08917ab5`](https://github.com/trymirai/uzu/commit/d96d08917ab5a3d59eeb78f6900865160d984727) | `quantization` | faster qmv (#330) | T29 |
| 2026-04-10 | [`32655c2db262`](https://github.com/trymirai/uzu/commit/32655c2db26275ca53337b1fbd2285e524299ad3) | `quantization` | RHT (#277) | T12, T40 |
| 2026-04-11 | [`9d5c787f7afb`](https://github.com/trymirai/uzu/commit/9d5c787f7afb18e659fcbbb6df733ac3c44a98fd) | `kernels` | 'VARIANTS'-aware 'THREADS' and 'GROUPS' (#339) | T36 |
| 2026-04-11 | [`df26ead54a84`](https://github.com/trymirai/uzu/commit/df26ead54a8484f6f30ea8953c55d9d4e5c59d3e) | `quantization` | Faster quantized matmul for small suffix_len (#340) | T30 |
| 2026-04-15 | [`c7a54997c5b5`](https://github.com/trymirai/uzu/commit/c7a54997c5b5e30cd6555ccba7e2ce35c3ca05be) | `quantization` | faster qdot for 8-bit (#347) | T29 |
| 2026-04-24 | [`4971bc88ff46`](https://github.com/trymirai/uzu/commit/4971bc88ff4612973183cc0bba66d11a1babc330) | `kernels` | remove thread group mem in mpp (#350) | T2 |
| 2026-04-27 | [`2e9412558915`](https://github.com/trymirai/uzu/commit/2e941255891574b7f0574d30b9753c1d8037d04b) | `memory` | fix streaming and memory issue (#371) | T16 |
| 2026-04-28 | [`419082cb7000`](https://github.com/trymirai/uzu/commit/419082cb7000c3e84b7373ac91f2e71c73756c7b) | `quantization` | Speed up AWQ (#375) | T29, T30 |
| 2026-04-28 | [`bf69b7bba81e`](https://github.com/trymirai/uzu/commit/bf69b7bba81e6002221bf171a4d013297a4f4b1c) | `kv-cache` | Update kv cache layout (#373) | T17 |
| 2026-05-12 | [`40708e01a9e4`](https://github.com/trymirai/uzu/commit/40708e01a9e4abb158b7478dddda4eedc4c4ceeb) | `memory` | Migration to allocations (#349) | T16 |
| 2026-05-12 | [`e32d68a07d1b`](https://github.com/trymirai/uzu/commit/e32d68a07d1b0527b85a60ee5db6b555672a7fcd) | `memory` | Sparse buffers (#379) | T17 |
| 2026-05-14 | [`9664a1375097`](https://github.com/trymirai/uzu/commit/9664a13750975138c3adc11fea8e5b73a5202619) | `model-architecture` | Simplify MoE (#410) | T54 |
| 2026-05-15 | [`eb93dfcb9484`](https://github.com/trymirai/uzu/commit/eb93dfcb94849494317efdd35494ea29adea1c9f) | `memory` | Temporary allocator optimization (#417) | T16 |
| 2026-05-17 | [`153837f0ef99`](https://github.com/trymirai/uzu/commit/153837f0ef99cc71471da984e0b9686f2f129761) | `kv-cache` | Cross-layer KV cache sharing (#428) | T48 |
| 2026-05-19 | [`5c3dc00df293`](https://github.com/trymirai/uzu/commit/5c3dc00df2930898d0d4281b50c0f33a3bc024d6) | `kernels` | Unify Gemm (#411) | T1, T2 |
| 2026-05-21 | [`28fed454ee07`](https://github.com/trymirai/uzu/commit/28fed454ee07312050dd0ad2892297640ebfd96f) | `kv-cache` | KV cache sparse buffers (#434) | T17 |
| 2026-05-22 | [`571d76717c96`](https://github.com/trymirai/uzu/commit/571d76717c969e8399201b1703c7365499ea4465) | `memory` | Use max context length for backends with sparse buffers (#438) | T17 |
| 2026-05-25 | [`7ade24dfd1f0`](https://github.com/trymirai/uzu/commit/7ade24dfd1f0d79d1bd833cd60d044582996721e) | `quantization` | Unified Quantized Gemm (#432) | T1, T3 |
| 2026-05-28 | [`2a6beca8b5e0`](https://github.com/trymirai/uzu/commit/2a6beca8b5e086aabe364d660713bbb712dc6c90) | `quantization` | Symmetric quants (#456) | T3 |
| 2026-05-28 | [`43dcba2606cf`](https://github.com/trymirai/uzu/commit/43dcba2606cf087ef6bfbba54baed8cbb2034a0c) | `quantization` | Group size 16 quant (#455) | T3 |
| 2026-05-28 | [`4d0861105cd3`](https://github.com/trymirai/uzu/commit/4d0861105cd341892a9ba1c03ce83832e481fa03) | `kernels` | add in_place TensorAddScale (#457) | T36 |
| 2026-05-28 | [`db8613d5754c`](https://github.com/trymirai/uzu/commit/db8613d5754c66096f5f3a520a807eafb8fd4497) | `kernels` | Mixed precision matmul (#451) | T1 |
| 2026-05-29 | [`aee00c82a3c0`](https://github.com/trymirai/uzu/commit/aee00c82a3c0f8592f76647baa8948d3164922ec) | `build` | Reduce matmul variants (#462) | T37 |
| 2026-05-29 | [`d631236398a1`](https://github.com/trymirai/uzu/commit/d631236398a105f65aacd3240607bddd15d95c84) | `tooling` | Benchmark device memory stats (#461) | — |
| 2026-05-31 | [`d32e99756973`](https://github.com/trymirai/uzu/commit/d32e997569737596c79a7dc4d3a54f680a8a00a5) | `quantization` | add qmm mxu | T2 |
| 2026-06-02 | [`44f8a55c214e`](https://github.com/trymirai/uzu/commit/44f8a55c214e86ae9863e739d401b2fe43d14092) | `attention` | q-only attention (#482) | T48 |
| 2026-06-03 | [`08b45105a41e`](https://github.com/trymirai/uzu/commit/08b45105a41eae445194a0d10c5990548f907403) | `tooling` | Decoding loop benches (#487) | — |
| 2026-06-03 | [`18ccba93e6f7`](https://github.com/trymirai/uzu/commit/18ccba93e6f7e27ba194c94297a828b2edea7496) | `memory` | Tighten allocator alignment and granularity (#488) | T16, T17 |
| 2026-06-03 | [`2600dd291698`](https://github.com/trymirai/uzu/commit/2600dd291698128f76abe00e5cf7f88770689c63) | `tooling` | Forward pass benches (#486) | — |
| 2026-06-03 | [`3e194a193eff`](https://github.com/trymirai/uzu/commit/3e194a193efff6ef35406f5bef62f10632418818) | `attention` | speedup delta net prefil (#489) | T20 |
| 2026-06-03 | [`41b2e5434eb2`](https://github.com/trymirai/uzu/commit/41b2e5434eb207ad848f0ad48a109d523fcf271d) | `kernels` | add split-k gemm | T31, T33 |
| 2026-06-03 | [`4ec41e1fa4c3`](https://github.com/trymirai/uzu/commit/4ec41e1fa4c309db25f55133e4bf44a2adc79b2e) | `kernels` | Per-forward RoPE (#491) | — |
| 2026-06-03 | [`7b2614e86b20`](https://github.com/trymirai/uzu/commit/7b2614e86b20479df73ff66ea9be70d0ceed90b0) | `kernels` | unified gemv | T4 |
| 2026-06-03 | [`85f64ef14334`](https://github.com/trymirai/uzu/commit/85f64ef1433463d3650c8682d9ea4e0136eddbf5) | `attention` | Faster Qwen3.5 (#474) | T20, T21 |
| 2026-06-06 | [`2a8ef0255e7d`](https://github.com/trymirai/uzu/commit/2a8ef0255e7d4a0f6ba6147e902fa5300d31e797) | `loading-startup` | fix preheat | T38 |
| 2026-06-07 | [`44d8451dc993`](https://github.com/trymirai/uzu/commit/44d8451dc993a674f9a27a388f19890287a52b0b) | `quantization` | prepare for lloyd-max (#516) | T4 |
| 2026-06-07 | [`a67ed673cc85`](https://github.com/trymirai/uzu/commit/a67ed673cc852a6e63d6b4f4de70c870c1c6805c) | `sampling-output` | Unified sampling (#517) | T53 |
| 2026-06-07 | [`f0c3f4d45fcd`](https://github.com/trymirai/uzu/commit/f0c3f4d45fcda4419ad6c5fbcda2896d88bcc902) | `loading-startup` | warmup session instead of kernel preheat | T38 |
| 2026-06-12 | [`7aded8082d5c`](https://github.com/trymirai/uzu/commit/7aded8082d5cc7204662a0a2753668a0a6e92158) | `tooling` | Benches with test harness (#536) | — |
| 2026-06-15 | [`4034d56ba6e0`](https://github.com/trymirai/uzu/commit/4034d56ba6e06256bd94fc7324c3968a5dafaa08) | `tooling` | Introduce cold pool buffers for benchmarking memory-bound kernel (#537) | — |
| 2026-06-15 | [`6b52bd69dd7a`](https://github.com/trymirai/uzu/commit/6b52bd69dd7a2dd1e425db270ec150b29b4b60b6) | `kernels` | Introduce Metal device tiers and tier-tuned GEMV/QMV dispatch (#529) | T4, T39 |
| 2026-06-15 | [`d3cce5090971`](https://github.com/trymirai/uzu/commit/d3cce5090971fb567c7274d9ee4d31df6b597b78) | `model-architecture` | Extend MoE kernels for 'Gemma4' (#542) | T54 |
| 2026-06-16 | [`26dbd7da8627`](https://github.com/trymirai/uzu/commit/26dbd7da8627a28564741c08e1b2aff85908af8e) | `cpu-overhead` | optimize chat session stats collection | T52 |
| 2026-06-17 | [`709eb931a79b`](https://github.com/trymirai/uzu/commit/709eb931a79b5c44312f5d3851e137126ff74c1c) | `kernels` | Optimize GEMM: small M tunning for MXU (#547) | T2 |
| 2026-06-18 | [`61e1128b4147`](https://github.com/trymirai/uzu/commit/61e1128b4147293e1e24456d0ba05a9800ebfff7) | `speculative-decoding` | support BuildPathMatrix kernels (#554) | T23 |
| 2026-06-22 | [`1edbd33a30b7`](https://github.com/trymirai/uzu/commit/1edbd33a30b7b46222b08606a3f95ba8dc030ad9) | `speculative-decoding` | Support 'BuildPrefixBeta' (#555) | T23 |
| 2026-06-23 | [`711687d0f001`](https://github.com/trymirai/uzu/commit/711687d0f001c5c546212a47e8a6414b1d35624e) | `speculative-decoding` | Use euler tour (#557) | T23 |
| 2026-06-25 | [`3a4ff207c453`](https://github.com/trymirai/uzu/commit/3a4ff207c453578ca935c536f8715339e104aff9) | `kernels` | Support strict mxu and matmul without accumulation (#564) | T2 |
| 2026-06-29 | [`5f01024ba4e5`](https://github.com/trymirai/uzu/commit/5f01024ba4e59ee72759b9e01a195c4e45214bf0) | `speculative-decoding` | Support BuildTreeGram Kernel (#569) | T23 |
| 2026-07-01 | [`b01d6383f432`](https://github.com/trymirai/uzu/commit/b01d6383f4325ae9d3789a0a1980253c974d467c) | `speculative-decoding` | Support 'BuildTreeOut' kernel (#572) | T23 |
| 2026-07-03 | [`35190242cd52`](https://github.com/trymirai/uzu/commit/35190242cd52d8c3ec4f6e6e4be88e4928dc8667) | `speculative-decoding` | Support 'TreeUpdateSolve' kernel (#576) | T23 |
| 2026-07-03 | [`71f14a4d2c0a`](https://github.com/trymirai/uzu/commit/71f14a4d2c0a6666f8177e40fabf26ebd7f551c0) | `kernels` | Big refactor (#545) | T40 |
| 2026-07-06 | [`adb97643730e`](https://github.com/trymirai/uzu/commit/adb97643730ef22c1dd76b2fc8126390f5b9b3a5) | `attention` | Generalize attention Q/KV modes (#582) | T48 |
| 2026-07-08 | [`179307cda1c7`](https://github.com/trymirai/uzu/commit/179307cda1c7272ad820568910be4c1ca067d62f) | `speculative-decoding` | Support DFlash Model (#588) | T8 |
| 2026-07-10 | [`5e16f9030351`](https://github.com/trymirai/uzu/commit/5e16f90303519c22c5ffa8354860aee92d3f2693) | `kernels` | Support mixed precision simdgroup mma (#599) | T1, T31 |
| 2026-07-11 | [`6597e3beb7f7`](https://github.com/trymirai/uzu/commit/6597e3beb7f71c1010410bd85121b60c759516aa) | `attention` | Chunked GDN (#589) | T5 |
| 2026-07-14 | [`0430f214c1eb`](https://github.com/trymirai/uzu/commit/0430f214c1ebcb42ac4e969d26e13c81681d3cd7) | `speculative-decoding` | Support gated deltanet tree 'conv_scan' kernels (#605) | T23 |
| 2026-07-14 | [`15b8e73c83ac`](https://github.com/trymirai/uzu/commit/15b8e73c83aca4c305e297310600c06add786080) | `speculative-decoding` | Gated Deltanet StateAdvance (#606) | T23 |
| 2026-07-15 | [`8377b7657bbd`](https://github.com/trymirai/uzu/commit/8377b7657bbd49fc1d6560e88bcd80e19a5fe7e9) | `speculative-decoding` | GDN speculation (#609) | T23 |
| 2026-07-19 | [`032f21473494`](https://github.com/trymirai/uzu/commit/032f214734946e443975457fca0493c24e1d9640) | `sampling-output` | RadixTopKSmall (#617) | T50 |
| 2026-07-20 | [`1d20de0558f8`](https://github.com/trymirai/uzu/commit/1d20de0558f85c884b27c9d98b1646ca14688658) | `speculative-decoding` | DFlash draft forward (#621) | T8 |
| 2026-07-20 | [`5ebe4e9c9336`](https://github.com/trymirai/uzu/commit/5ebe4e9c9336bad8328981e19abbb61dc3bd08a3) | `attention` | AttentionLastQuery for Weaver (#618) | T9 |
| 2026-07-20 | [`c0c6a0858648`](https://github.com/trymirai/uzu/commit/c0c6a085864807722e45f0d55c0576b98407a717) | `sampling-output` | GatherGemv and Sparse readout (#619) | T18 |
| 2026-07-21 | [`0d7768e51725`](https://github.com/trymirai/uzu/commit/0d7768e51725db1e8ed513fdc85e64aeb6f96a87) | `speculative-decoding` | Weaver forward (#624) | T9 |
| 2026-07-21 | [`1841da81559e`](https://github.com/trymirai/uzu/commit/1841da81559e28b30f969206a1ce4b26e7687b2e) | `speculative-decoding` | DFlashTfm (#625) | T8, T9 |
| 2026-07-22 | [`8a40964f2f39`](https://github.com/trymirai/uzu/commit/8a40964f2f3912af722fae1dbd9d59317dfdcc59) | `sampling-output` | better RadixTopK tuning, 18% faster (#632) | T50 |
| 2026-07-22 | [`a9853515541f`](https://github.com/trymirai/uzu/commit/a9853515541f498142c34ba13521ca1b28870292) | `speculative-decoding` | GPU-resident DFlash tree construction (#628) | T10 |
| 2026-07-24 | [`50fbd82b772a`](https://github.com/trymirai/uzu/commit/50fbd82b772a576775b19ff379e7951b4cd86deb) | `speculative-decoding` | Weaver cleanup + speedup (#637) | T9 |
| 2026-07-25 | [`be76599ed8c2`](https://github.com/trymirai/uzu/commit/be76599ed8c21b05046ae2083bad74b67a7d8f88) | `quantization` | activation quantization | T14 |
| 2026-07-27 | [`6ad005d6c868`](https://github.com/trymirai/uzu/commit/6ad005d6c8683346a195899b4b7ee2cff7d91143) | `quantization` | A8W8 bias/zp perf (#647) | T14 |
| 2026-07-28 | [`762cba252694`](https://github.com/trymirai/uzu/commit/762cba25269434dbf58c0834231fa28092c1ac2b) | `speculative-decoding` | Integrate speculator (#640) | T7, T8, T51 |
| 2026-07-29 | [`5579675760eb`](https://github.com/trymirai/uzu/commit/5579675760eb7c9e0fc0e500922a3e88b7651f60) | `build` | Per-file metallib (#660) | T37 |
| 2026-07-29 | [`780d4901cbdb`](https://github.com/trymirai/uzu/commit/780d4901cbdbaed176cdf2cd08b62b4d9c37f2b8) | `speculative-decoding` | Weaver speedup(10%) + cleanup (#658) | T9 |
| 2026-07-29 | [`95de8b22d724`](https://github.com/trymirai/uzu/commit/95de8b22d724bf41b8f1f85f4a3268ef448f0647) | `tooling` | Capture gpu trace (#659) | — |
| 2026-07-29 | [`ba3a8357ca85`](https://github.com/trymirai/uzu/commit/ba3a8357ca851a71d75469028ee76ff76530d1cf) | `build` | Compress metallib in release builds (#662) | T37 |
| 2026-07-31 | [`4978ea27a1f0`](https://github.com/trymirai/uzu/commit/4978ea27a1f0f366043ba6dcd07eb6c349d97632) | `quantization` | Signed Quantized Weights (#649) | T14, T34 |
| 2026-07-31 | [`702c172ec56a`](https://github.com/trymirai/uzu/commit/702c172ec56a60b584fd8c471fdce86483c02131) | `kernels` | state_kv_projection fusion gemm append_kv and cleanups (#665) | T41 |
| 2026-08-06 | [`abd5e696b5fe`](https://github.com/trymirai/uzu/commit/abd5e696b5fe8dd52e1fe4a0fc03844e795c870a) | `speculative-decoding` | weaver update | T9 |
| 2026-08-07 | [`1d426509dcfc`](https://github.com/trymirai/uzu/commit/1d426509dcfcaf2b611a19af723932ce8629f850) | `quantization` | Apply A8W4/8 optimizations (#687) | T14 |
| 2026-08-07 | [`b7c757f6b9f6`](https://github.com/trymirai/uzu/commit/b7c757f6b9f66a228154de7ffd826a000fd97e31) | `kernels` | Cleanup matmul dispatch (1/n) (#688) | T1 |
| 2026-08-10 | [`9bc4cbdadd57`](https://github.com/trymirai/uzu/commit/9bc4cbdadd575e3f3111c86a390241141abf4655) | `quantization` | Enable quantized PLE and unify weight-matrix loading (#693) | T57 |
| 2026-08-13 | [`47c67a4fca38`](https://github.com/trymirai/uzu/commit/47c67a4fca385d9545aa2b79b440023c0e8dedb7) | `speculative-decoding` | Causal swa dflash (#709) | T8 |
| 2026-08-13 | [`ae053c440cbd`](https://github.com/trymirai/uzu/commit/ae053c440cbdae8e21d7abf79a1beee544a0176c) | `speculative-decoding` | DFlashTfm improvements (#696) | T8, T30 |
| 2026-08-14 | [`c36dc5b13c66`](https://github.com/trymirai/uzu/commit/c36dc5b13c667516a483dc12e0b91d284cda4980) | `speculative-decoding` | weaverless dflash 16 batch size (#711) | T8 |
| 2026-08-17 | [`aae4e743ebf8`](https://github.com/trymirai/uzu/commit/aae4e743ebf839211d3c8f0a3246dcd1f834702a) | `quantization` | RHT Block improvements + ActivationTransform fusion (#704) | T12, T14 |
| 2026-08-18 | [`3deb0224b7de`](https://github.com/trymirai/uzu/commit/3deb0224b7de268b5d89d0233d46248cb1f96250) | `speculative-decoding` | Research tree construction (#736) | T9 |
| 2026-08-18 | [`8be3a99dae06`](https://github.com/trymirai/uzu/commit/8be3a99dae0622b678928fe7cd42cc8ef67343aa) | `kernels` | Improve DeviceProfile for better tuning (#731) | T39 |
| 2026-08-18 | [`ebfb07085dcb`](https://github.com/trymirai/uzu/commit/ebfb07085dcbebfeb2d651ce9aa262bd611db23e) | `memory` | Shareable weights (#733) | T56 |
| 2026-08-19 | [`968a25e245ee`](https://github.com/trymirai/uzu/commit/968a25e245ee05ad9fe769c1342f28e4c004cd87) | `kernels` | adjust tiling for non-8 aligned batch sizes | T30, T31, T39 |
| 2026-08-24 | [`040adf2fa9ed`](https://github.com/trymirai/uzu/commit/040adf2fa9eda4194e5ed0a0cb591b58479b8c23) | `quantization` | Improve small-M INT8 GEMM scheduling (#764) | T14, T30, T33 |
| 2026-08-24 | [`0cf3b02fe0f6`](https://github.com/trymirai/uzu/commit/0cf3b02fe0f65504ab4c8ea18c3710f7be1ff3cb) | `build` | Shard metal compilation (#758) | T37 |
| 2026-08-24 | [`45ab1a2a919d`](https://github.com/trymirai/uzu/commit/45ab1a2a919dafb94f2badc67d75c3280185853c) | `build` | More fine grained cache key (#757) | T37 |
| 2026-08-24 | [`ff43a2a17c2a`](https://github.com/trymirai/uzu/commit/ff43a2a17c2a3c501804cf7d8fa2333c7c2f9ecb) | `speculative-decoding` | Per-device speculative suffix size (#763) | T9 |
| 2026-08-26 | [`1f190fb8c409`](https://github.com/trymirai/uzu/commit/1f190fb8c4099ff526127986d0b75ea400d17174) | `kv-cache` | Hotfix support ring KV caches for noncausal attention (#775) | T46 |
| 2026-08-26 | [`74fa465a4439`](https://github.com/trymirai/uzu/commit/74fa465a4439752be90e5c1e3fe74491cc5ca1ad) | `kv-cache` | Support ring KV caches for noncausal attention (#761) | T46 |
| 2026-08-26 | [`8af3f886d60e`](https://github.com/trymirai/uzu/commit/8af3f886d60e874f72f4d76627e4dfcb4e632047) | `attention` | Add AttentionGemmGrouped (#765) | T6, T26 |
| 2026-08-26 | [`bd3c8983f5f1`](https://github.com/trymirai/uzu/commit/bd3c8983f5f179066cdf2c24ef794ade4bac8f86) | `quantization` | New generic qmv + tuning (#741) | T4, T29, T39 |
| 2026-08-29 | [`74cd612b8586`](https://github.com/trymirai/uzu/commit/74cd612b8586a291142c3f3fd8da5e3fa67c8859) | `kernels` | update device profile (#780) | T39 |
| 2026-08-30 | [`c3d14d1f9905`](https://github.com/trymirai/uzu/commit/c3d14d1f9905e41002883cddc76793f8b3d9004b) | `kv-cache` | Text prefix match (#778) | T24 |
| 2026-09-01 | [`344b78031b23`](https://github.com/trymirai/uzu/commit/344b78031b239111c2a3937107ad334c0893c0f7) | `kernels` | delete device profile | T39 |
| 2026-09-03 | [`c7d29276383d`](https://github.com/trymirai/uzu/commit/c7d29276383df0bfeb6364b9a22fd0d0f2c330be) | `memory` | Hotfix memory usage (#794) | T16 |
| 2026-09-04 | [`b1353b1bb765`](https://github.com/trymirai/uzu/commit/b1353b1bb7658e21092b20052a1add26dc9640b9) | `cpu-overhead` | Reuse IOReport Handle (#798) | T52 |
| 2026-09-06 | [`31d937305cce`](https://github.com/trymirai/uzu/commit/31d937305cce1e4ba91a70beff0584f015f22b90) | `build` | Cut Metal build time and peak memory (#790) | T37 |
| 2026-09-16 | [`de0e0987b2ee`](https://github.com/trymirai/uzu/commit/de0e0987b2ee11b422f47dd75be80cefe1df026e) | `speculative-decoding` | Dflash v2 (#814) | T8 |
| 2026-09-20 | [`88b652c9823a`](https://github.com/trymirai/uzu/commit/88b652c9823a2ec09fd75381f9891a0f85f0b535) | `build` | metallib libcompression lzfse (#843) | T37 |
| 2026-09-24 | [`2095266fa727`](https://github.com/trymirai/uzu/commit/2095266fa72793f2fb3844662a06c9a5f1ea51c0) | `loading-startup` | Model format 0.17.0 (#863) | T35 |
| 2026-09-24 | [`40cc9df7c91a`](https://github.com/trymirai/uzu/commit/40cc9df7c91a2f94aa6be97b4778dec69e2d2d33) | `quantization` | Untied readout uses LinearMatmul(A8W8/4) (#862) | T14, T57 |
| 2026-09-24 | [`5c7d7219a23b`](https://github.com/trymirai/uzu/commit/5c7d7219a23b0ca8d7898ed64bb8990f2d8e6f02) | `kernels` | Model format 0.16.1 (qkvg + reasoning config) (#856) | T41 |
| 2026-09-24 | [`5df819608277`](https://github.com/trymirai/uzu/commit/5df81960827797905b528d72bc461409e208dea0) | `speculative-decoding` | Use BF16 logits for DFlash readout and remove widened output (#859) | T8 |
| 2026-09-27 | [`fd0674445f3b`](https://github.com/trymirai/uzu/commit/fd0674445f3b836420fd25329c22cf21322952da) | `build` | Replace async build tasks with Rayon parallelism (#867) | T37 |
| 2026-09-29 | [`72c48b316709`](https://github.com/trymirai/uzu/commit/72c48b316709c0c49a3bb1eee774ff8f00dd26b4) | `quantization` | Fix output RHT for low-batch matmul and bias ordering (#874) | T12 |
| 2026-09-30 | [`71d7d1889cec`](https://github.com/trymirai/uzu/commit/71d7d1889cecd723adf31aed693c29aca10c82a1) | `attention` | Split long-cache prefill attention (#875) | T26 |
| 2026-10-01 | [`2f0737834475`](https://github.com/trymirai/uzu/commit/2f07378344758bba7829baa9a8a1ecd544412a0e) | `hardware-backends` | Big refactor (metal4 gone out of control) (#796) | T15, T16 |
| 2026-10-01 | [`74f5d52a0a51`](https://github.com/trymirai/uzu/commit/74f5d52a0a510a47e798037e9e2437c322aaec9c) | `attention` | Route short BF16 suffixes through grouped MXU attention (#879) | T6 |
| 2026-10-03 | [`3a11b5d10f15`](https://github.com/trymirai/uzu/commit/3a11b5d10f1561ab430bbd9659e1b13597bc23c2) | `model-architecture` | Burn MoE (#886) | T54 |
| 2026-10-03 | [`4d880766f5a4`](https://github.com/trymirai/uzu/commit/4d880766f5a4137b63d56c3924e7a2e403b0ccc6) | `quantization` | Embedding unification and support trellis D4S4 embedding (#876) | T57 |
| 2026-10-05 | [`b8a82f03b758`](https://github.com/trymirai/uzu/commit/b8a82f03b7581dbe5360b5cdb592de6913b1d590) | `memory` | Sparse buffer rewrite (#890) | T17 |
| 2026-10-06 | [`53ef316c0359`](https://github.com/trymirai/uzu/commit/53ef316c0359c54090bcaf7a2a6dddde62bb801f) | `quantization` | Trellis activation transform (#884) | T27 |
| 2026-10-06 | [`663d27ffe9c9`](https://github.com/trymirai/uzu/commit/663d27ffe9c97522be93bc80f2ed57c54ba19709) | `quantization` | Trellis projection for M5 (#888) | T27 |
| 2026-10-06 | [`d4e7d6478152`](https://github.com/trymirai/uzu/commit/d4e7d6478152bef51b4e644c0fe8d9523d92026b) | `graphs-compilation` | Use Metal 4 compiler for compute pipelines (#896) | T37 |
| 2026-10-09 | [`3c06bed9651b`](https://github.com/trymirai/uzu/commit/3c06bed9651b63d82bdbea09554ec9757f0120e5) | `quantization` | faster suffix=16 A8W4 (#911) | T14 |
| 2026-10-09 | [`6c4fa4f04e83`](https://github.com/trymirai/uzu/commit/6c4fa4f04e8361a0ec0bf0414ea68b552f9c57f1) | `build` | delete unused matmul shapes and variants (#905) | T2, T3, T14, T29, T37 |
| 2026-10-09 | [`8ad7fa4c3b80`](https://github.com/trymirai/uzu/commit/8ad7fa4c3b804956ae95c77370239794bca45576) | `tooling` | gpu timestamps recording | — |
| 2026-10-09 | [`c92723bdc04e`](https://github.com/trymirai/uzu/commit/c92723bdc04e40f55286de458a457172ce62c5b6) | `quantization` | Vectorized Hadamard (#910) | T12 |
| 2026-10-09 | [`fba8c21aa232`](https://github.com/trymirai/uzu/commit/fba8c21aa2321ffd83a0b1004421cdddcdf71808) | `speculative-decoding` | Use grouped attention for tree verify (#908) | T6, T7 |
| 2026-10-09 | [`fbf74e150492`](https://github.com/trymirai/uzu/commit/fbf74e150492a37e8a51c55286dc4bac720250db) | `quantization` | drop 8-bit scale+bias matmul kernels (#909) | T3 |
| 2026-10-12 | [`14163e07516c`](https://github.com/trymirai/uzu/commit/14163e07516c8aff10ca42ac2b817fe82b4d580d) | `kernels` | Remove gpu fill zeros command (#926) | T43 |
| 2026-10-12 | [`401d4d9e30ed`](https://github.com/trymirai/uzu/commit/401d4d9e30ed32d4be4b84a1fb3ba63d1c3877bf) | `graphs-compilation` | Revert "Use Metal 4 compiler for compute pipelines (#896)" (#931) | T37 |
| 2026-10-12 | [`8b5aed4bf99b`](https://github.com/trymirai/uzu/commit/8b5aed4bf99bd3082c31f2ae305cc73ae842182b) | `kernels` | Manual blit to workaround profiling segfault (#934) | T43 |
| 2026-10-12 | [`bd374af56722`](https://github.com/trymirai/uzu/commit/bd374af567221e281538de47987ce35429f91376) | `speculative-decoding` | Add tuned weaver qmv routing (#927) | T9, T30 |
| 2026-10-12 | [`e632c2cac50a`](https://github.com/trymirai/uzu/commit/e632c2cac50ae2cb00856fe3b20ff69024224c39) | `speculative-decoding` | Fuse insert_childernen into top_children (#928) | T9 |
| 2026-10-12 | [`f9d747746e8a`](https://github.com/trymirai/uzu/commit/f9d747746e8a59e95d05b8596f526866f2ce30aa) | `attention` | Fuse sigmoid gate into Attention (#930) | T47 |
| 2026-10-13 | [`ce6298cb7be8`](https://github.com/trymirai/uzu/commit/ce6298cb7be85667add47eb9dd198473f4528b91) | `kernels` | speedup prefill | T5, T33 |
| 2026-10-15 | [`09ef61fd8505`](https://github.com/trymirai/uzu/commit/09ef61fd8505723817095a844ec02a40043e28e2) | `kv-cache` | int8 kv cache layout, update, prepare | T13 |
| 2026-10-15 | [`72286062d735`](https://github.com/trymirai/uzu/commit/72286062d7356a69e14d9513f44d38c38bb160f6) | `kv-cache` | INT8 KV cache wiring, grouped attention kernel (#943) | T6, T13, T26, T29, T45 |
| 2026-10-15 | [`86334b4c0558`](https://github.com/trymirai/uzu/commit/86334b4c055880fa3447c72e0cbfbb56deafebc8) | `quantization` | Int8 mxu decode gemm (#951) | T14, T34 |
| 2026-10-16 | [`2c16e96796de`](https://github.com/trymirai/uzu/commit/2c16e96796de84abccf5ade4ef295f464d2b2a87) | `attention` | M5 attention route cleanup + speedup (#973) | T6 |
| 2026-10-16 | [`597e5e5013cb`](https://github.com/trymirai/uzu/commit/597e5e5013cbd05cd4a676e6533587ced96e3901) | `kv-cache` | support muse_glimmer int8 attention (#971) | T13 |
| 2026-10-17 | [`5baa58b71dfb`](https://github.com/trymirai/uzu/commit/5baa58b71dfbf7ec125841a02972d54f1bb821a8) | `cpu-overhead` | Asyncify part 1 (for webgpu) (#975) | T44 |
| 2026-10-19 | [`e6399cb15b26`](https://github.com/trymirai/uzu/commit/e6399cb15b26c3e6c0050d508344bfc66237bbdc) | `memory` | remove residency set for sparse queue (#988) | T17 |
| 2026-10-19 | [`e744e7cf4dc5`](https://github.com/trymirai/uzu/commit/e744e7cf4dc52e14f127d201aa04d24efb07a0c7) | `attention` | Chunked GDN improvements (#978) | T5, T21 |
| 2026-10-21 | [`2229bf8521ec`](https://github.com/trymirai/uzu/commit/2229bf8521ecfca6e6f6a6ff73aaa09ed2ea9b6c) | `quantization` | some trellis gemm optimizations (#998) | T27 |
| 2026-10-21 | [`2968097ab20c`](https://github.com/trymirai/uzu/commit/2968097ab20c66acbf1797b292c29bf18f71882c) | `attention` | grouped attention for pre M5 chips (#979) | T6 |
| 2026-10-21 | [`43e9fe3dd88d`](https://github.com/trymirai/uzu/commit/43e9fe3dd88deafa9a4e34070efee5d22c62bc53) | `speculative-decoding` | Fuse gdn tree verify (#996) | T23 |
| 2026-10-21 | [`c812cf9bae50`](https://github.com/trymirai/uzu/commit/c812cf9bae500f261b38de6e36beedf236ae9d6d) | `tooling` | gpu timestamps recording | — |
| 2026-10-22 | [`333c5f2b6125`](https://github.com/trymirai/uzu/commit/333c5f2b61253102dd7a0637a5d95984b93d63c0) | `quantization` | Decode all trellis formats from one reversed little-endian tape (#1004) | T27 |
| 2026-10-27 | [`13b138ebaa94`](https://github.com/trymirai/uzu/commit/13b138ebaa943ad4175dd8b07c68fd1447f4da6b) | `speculative-decoding` | fuse weaver top_children and frontier_selection (#1022) | T9 |
| 2026-10-28 | [`1763a366c048`](https://github.com/trymirai/uzu/commit/1763a366c048e2065343619a28524d493faf5391) | `memory` | Optimize weight layout for untied readout (#1027) | T34 |
| 2026-10-28 | [`6d966161514d`](https://github.com/trymirai/uzu/commit/6d966161514d6905ef7682ff3c69709673746e1f) | `kernels` | Remove f32 matmul (#1026) | T37 |
| 2026-10-29 | [`00062e72ae08`](https://github.com/trymirai/uzu/commit/00062e72ae08cdbf1b51e22d3b0f8186676275fe) | `kernels` | Resume float matmul output (#1029) | T37 |
| 2026-10-29 | [`d1b906462267`](https://github.com/trymirai/uzu/commit/d1b9064622677650253fb26c8300cd7fba38e026) | `sampling-output` | Add decision models support into uzu-engine (#1031) | T18 |
| 2026-10-29 | [`ece61cb866bf`](https://github.com/trymirai/uzu/commit/ece61cb866bf8f94b9112bf894045347976abde8) | `kernels` | Optimize and unify low-batch matmul (#1023) | T4, T29, T30, T39 |
| 2026-10-30 | [`6141a641bdeb`](https://github.com/trymirai/uzu/commit/6141a641bdeb8b628974bcb5bcc3326666ae3834) | `kernels` | reuse and optimize reduce_k_slices (#1036) | T33 |
| 2026-10-30 | [`a1713f31ebf8`](https://github.com/trymirai/uzu/commit/a1713f31ebf84432db69358867f71646aa79f5e5) | `sampling-output` | Decision model CLI support (#1039) | T18 |
| 2026-10-30 | [`e4f5aa5432df`](https://github.com/trymirai/uzu/commit/e4f5aa5432df4490a94aaeac5922eaf58b6de17e) | `sampling-output` | Add decision models message processing (#1032) | T18 |
| 2026-11-01 | [`798803bba8fc`](https://github.com/trymirai/uzu/commit/798803bba8fc26b2afd61e9a8ae23ab9c16d3994) | `model-architecture` | Add MoE router, expert GEMV and combine kernels (#1000) | T54 |
| 2026-11-02 | [`a262d2fa9269`](https://github.com/trymirai/uzu/commit/a262d2fa9269d1fcac13a9690a03d0e273003e94) | `tooling` | Decision model benchmark metrics (#1053) | T18 |
| 2026-11-03 | [`e0c405cefe2f`](https://github.com/trymirai/uzu/commit/e0c405cefe2fd4388cf723611bc81a4cd86a2706) | `sampling-output` | Add decision models API description (#1064) | T18 |
| 2026-11-03 | [`ea52b58792fe`](https://github.com/trymirai/uzu/commit/ea52b58792fe406ddf5af7f93ab64a98f42b88be) | `kernels` | Faster pre-M5 prefill GEMM: f32 dequant staged as half, batch-only tile rule (#1061) | T31, T39 |
| 2026-11-04 | [`0b2a36633670`](https://github.com/trymirai/uzu/commit/0b2a3663367002625a488c0f7dba3529d51c18ee) | `attention` | Pre-m5 attention optimizations (#1059) | T6, T13 |
| 2026-11-04 | [`23ac62825968`](https://github.com/trymirai/uzu/commit/23ac6282596858de3938c2c513ed3df7fe757b3e) | `quantization` | Support Trellis decode for pre M5s (#1071) | T27, T29 |
| 2026-11-04 | [`69c64cbe2aa9`](https://github.com/trymirai/uzu/commit/69c64cbe2aa931bb8f82f8ad95ca82fa214691d2) | `quantization` | Support 2 bit symmetric row scale (Dash, MXU) (#1054) | T28 |
| 2026-11-04 | [`6d06d36a68b3`](https://github.com/trymirai/uzu/commit/6d06d36a68b380719f797a0c26aeb96ef408d1be) | `quantization` | Support Trellis GEMM for preM5 chips (#900) | T27 |
| 2026-11-04 | [`e7e7523cce14`](https://github.com/trymirai/uzu/commit/e7e7523cce144a79bbc7fcc948e31a65aebc4283) | `kernels` | Pre-M5 GEMM: aligned A copy, half-precision dequant (#1068) | T31 |
| 2026-11-05 | [`1866d189f91a`](https://github.com/trymirai/uzu/commit/1866d189f91a5083dbb1394eeaee07ff8ecdfb6d) | `quantization` | Decode Trellis weights without tail padding (#1076) | T27 |
| 2026-11-07 | [`9297d126f3b4`](https://github.com/trymirai/uzu/commit/9297d126f3b46ba07d003684b25b8e4f4e0dae70) | `speculative-decoding` | Conf Head (#1042) | T9, T51 |
| 2026-11-09 | [`3909d5b52124`](https://github.com/trymirai/uzu/commit/3909d5b521243edeccafb771a404706d221bc8a2) | `quantization` | 2bit gemv mxutiled (#1089) | T28, T34 |
| 2026-11-09 | [`4a386eba7cf8`](https://github.com/trymirai/uzu/commit/4a386eba7cf8290f17fca80bab3618f07548c937) | `cpu-overhead` | Simplify decode loop (#1078) | T11 |
| 2026-11-09 | [`c2afb5b0538f`](https://github.com/trymirai/uzu/commit/c2afb5b0538f63406de0a4df8f56d4817b715260) | `quantization` | pre M5 2bit for dash (#1090) | T28, T29, T30 |
| 2026-11-10 | [`48d8469b327a`](https://github.com/trymirai/uzu/commit/48d8469b327a69e528e516d7a28dc1de475b8450) | `quantization` | interleaved rows w4 layout | T34 |
| 2026-11-10 | [`63d10a6a95f7`](https://github.com/trymirai/uzu/commit/63d10a6a95f72c9339332c0b60366ad44f07c733) | `cpu-overhead` | Poll Metal feedback to reduce decode latency (#1098) | T44 |
| 2026-11-11 | [`f271cdfc3e0f`](https://github.com/trymirai/uzu/commit/f271cdfc3e0fd63edef0842779029550191763ad) | `sampling-output` | Radix top-k: single-dispatch exact select (#1102) | T50 |
| 2026-11-12 | [`0f56efe20b5e`](https://github.com/trymirai/uzu/commit/0f56efe20b5e6a8ad4bd53c8ab62ca76bf6c3e75) | `sampling-output` | Radix top-k: aligned loads for unaligned rows (#1106) | T50 |
| 2026-11-13 | [`0f6405cc3b50`](https://github.com/trymirai/uzu/commit/0f6405cc3b50b1ef8c0eea5ce148d0fb9460c801) | `speculative-decoding` | Support draft vocabulary prefixes (#1008) | T8 |
| 2026-11-13 | [`158162140250`](https://github.com/trymirai/uzu/commit/158162140250b1c5258b8616f210fd5afa611ad0) | `quantization` | Support Trellis model (#899) | T27 |
| 2026-11-13 | [`1b0eff2c95db`](https://github.com/trymirai/uzu/commit/1b0eff2c95db075984ae0f547587e1092774edd4) | `quantization` | Fix U2 group size and decouple block_k and group_size (#1137) | T3, T28 |
| 2026-11-13 | [`b49c861bdff2`](https://github.com/trymirai/uzu/commit/b49c861bdff2e19f1a10b3401e98832f36890872) | `hardware-backends` | add vulkan device selection | T59 |
| 2026-11-16 | [`1ccf18e14eb5`](https://github.com/trymirai/uzu/commit/1ccf18e14eb51b4be88c4ad6cb50d3d6641ea2b0) | `kv-cache` | Keys-only KVCacheUpdate for QSA indexer (#1162) | T25 |
| 2026-11-16 | [`63d712777b3a`](https://github.com/trymirai/uzu/commit/63d712777b3ac340dd71bba206bbc5db22159532) | `quantization` | Support RHT input size 128 (#1171) | T12 |
| 2026-11-16 | [`6e9c3a0ab29b`](https://github.com/trymirai/uzu/commit/6e9c3a0ab29bff09d73df7083fc0d6ffa3cfedb1) | `hardware-backends` | add vulkan GEMV shaders (#1178) | T58 |
| 2026-11-16 | [`a37877651aa4`](https://github.com/trymirai/uzu/commit/a37877651aa4030bf2381a37de94c575d3428380) | `hardware-backends` | rework the vulkan device core, buffers and pipeline cache (#1159) | T59 |
| 2026-11-16 | [`af39f489a6a7`](https://github.com/trymirai/uzu/commit/af39f489a6a70e4a6d3e90a1f1e2cae4745ab38d) | `hardware-backends` | add vulkan pointwise, norm and conv kernels (#1177) | T58 |
| 2026-11-16 | [`ee42368ece2d`](https://github.com/trymirai/uzu/commit/ee42368ece2d73ffe7091bd3e82dfcec0911f095) | `kernels` | Vectorize normalization (#1166) | T40 |
| 2026-11-16 | [`f3c43695d32b`](https://github.com/trymirai/uzu/commit/f3c43695d32bdaa0ae3927757a7cbd6f0382472c) | `quantization` | Fix 4bit gemv mxutiled routing (#1164) | T34 |
| 2026-11-16 | [`fba284dc4cc1`](https://github.com/trymirai/uzu/commit/fba284dc4cc1cc0fc0a4aecda394c7bd951c8642) | `kernels` | fma in hadamard butterfly (#1165) | T12 |
| 2026-11-16 | [`fd8a7517c7e4`](https://github.com/trymirai/uzu/commit/fd8a7517c7e446ccd4bece123a1ee5b173e53744) | `attention` | Block mean Attention Prepare for QSA indexer (#1163) | T49 |
| 2026-11-17 | [`56d4e35080b4`](https://github.com/trymirai/uzu/commit/56d4e35080b423123be181513f2923db18683a5a) | `quantization` | simplify quantized loading and fix kvs-dash support | T28, T57 |
| 2026-11-17 | [`5cf99ee14b40`](https://github.com/trymirai/uzu/commit/5cf99ee14b40c852372448d3301a2c10407e4f7e) | `kv-cache` | KVCacheUpdate: overlap copy loads(#1196) | T25 |
| 2026-11-17 | [`65cd1cdcf2de`](https://github.com/trymirai/uzu/commit/65cd1cdcf2dec7d517ac60e6aa8ff688d063567d) | `hardware-backends` | add vulkan GDN prefill kernels | T5, T20, T58 |
| 2026-11-17 | [`7b3bd79716ab`](https://github.com/trymirai/uzu/commit/7b3bd79716ab02190cdcab1504c04e47cbcf4f3e) | `hardware-backends` | add vulkan MoE kernels | T58 |
| 2026-11-17 | [`8b666cc056e2`](https://github.com/trymirai/uzu/commit/8b666cc056e2bf8dfe03afb0888e0707eae9b584) | `quantization` | Vectorize output RHT, delete scalar Hadamard (#1183) | T12 |
| 2026-11-17 | [`8f2572cfecf2`](https://github.com/trymirai/uzu/commit/8f2572cfecf20e3847bbcd34f9036d8f7e7d2f07) | `hardware-backends` | add vulkan GEMM shaders | T58 |
| 2026-11-17 | [`91156de16ead`](https://github.com/trymirai/uzu/commit/91156de16ead523a144bdc67f99146ca9909d32e) | `hardware-backends` | add vulkan GDN tree verification | T58 |
| 2026-11-17 | [`98553f668a4c`](https://github.com/trymirai/uzu/commit/98553f668a4cc2400ecd609c22763fc160891204) | `hardware-backends` | add the vulkan matmul kernel | T58 |
| 2026-11-17 | [`b6e7e1dbdf95`](https://github.com/trymirai/uzu/commit/b6e7e1dbdf95cc1bebd56de763e59f7a73528783) | `hardware-backends` | add vulkan sampling kernels | T53 |
| 2026-11-17 | [`b716986c0ec9`](https://github.com/trymirai/uzu/commit/b716986c0ec97ac81e3df39150a6af7508587ea0) | `hardware-backends` | add vulkan speculation kernels | T58 |
| 2026-11-17 | [`b9f29c3784cc`](https://github.com/trymirai/uzu/commit/b9f29c3784cc4c198f6bc4a02ed22ca42485595a) | `attention` | Fill the GPU for short-suffix attention decode (#1193) | T26 |
| 2026-11-17 | [`e971ff5ea51d`](https://github.com/trymirai/uzu/commit/e971ff5ea51de9c187945be783296f75240909b1) | `hardware-backends` | add vulkan attention kernels | T58 |
| 2026-11-17 | [`ff22c759bb3b`](https://github.com/trymirai/uzu/commit/ff22c759bb3b7317f917f55b92f12440533c9107) | `hardware-backends` | add vulkan GDN decode kernels | T20 |
| 2026-11-18 | [`db3c981d929b`](https://github.com/trymirai/uzu/commit/db3c981d929bd1988a038d6e2ab30eed928c9191) | `quantization` | Slop tied trellis (#1202) | T27, T57 |
| 2026-11-19 | [`6c3e3176ca13`](https://github.com/trymirai/uzu/commit/6c3e3176ca133719ece1b88e0b04035706aefa06) | `attention` | sparse simdgroup attention | T13, T49 |
| 2026-11-19 | [`7e949d3156f8`](https://github.com/trymirai/uzu/commit/7e949d3156f82f3d60197b36613fabe51000e9c6) | `attention` | Support Sparse MXU attention (#1204) | T49 |
| 2026-11-20 | [`45cd49160846`](https://github.com/trymirai/uzu/commit/45cd4916084610ca351b167b8b38e80c8c3745a3) | `attention` | AttentionBlockScore for QSA (#1212) | T49 |
| 2026-11-20 | [`7897d5229e3a`](https://github.com/trymirai/uzu/commit/7897d5229e3a6cd23fcd4f1ec0a7075942e6d1e8) | `quantization` | Bring back w4 symmetric simdgroup (#1218) | T3 |
| 2026-11-20 | [`b226ccacd169`](https://github.com/trymirai/uzu/commit/b226ccacd1691d8d4772d9ab5a3f2697e5b33641) | `attention` | Sparse attention: read blocks instead of slots (#1210) | T49 |
| 2026-11-20 | [`d2068a7c36fe`](https://github.com/trymirai/uzu/commit/d2068a7c36fe8671ddfb379dce7b20ef3a0a98ca) | `quantization` | Faster small batch preM5 W4 sym (#1219) | T30, T34 |
| 2026-11-21 | [`23ca9e006b38`](https://github.com/trymirai/uzu/commit/23ca9e006b38c7f1eccb512475b3bd16ae0132d0) | `speculative-decoding` | Cleanup and optimize specdec loop after #1080 (#1228) | T10 |
| 2026-11-21 | [`52eed7da2718`](https://github.com/trymirai/uzu/commit/52eed7da27185ac8fe22bce0882cd1c88260e0fb) | `speculative-decoding` | remove cpu bubble between drafter and verifier | T7, T10, T51 |
| 2026-11-21 | [`b9a96d091649`](https://github.com/trymirai/uzu/commit/b9a96d091649ea78852bc7667a3faac0c53cd8ca) | `speculative-decoding` | Submit dflash draft early (#1229) | T8, T10 |
| 2026-11-22 | [`254d51d52590`](https://github.com/trymirai/uzu/commit/254d51d52590d1c393bc58d034143d12f6aeb25c) | `attention` | Tiny gdn prefill speedup (#1233) | T5 |
| 2026-11-23 | [`48493bdf0110`](https://github.com/trymirai/uzu/commit/48493bdf0110d9996b2bf0f9bbca971ca7673a64) | `tooling` | add perfetto traces and CPU spans (#1238) | — |
| 2026-11-23 | [`91fc4169c174`](https://github.com/trymirai/uzu/commit/91fc4169c174941151db976e6b48975e0271ed6a) | `attention` | QSA: attend partial blocks from drafter (#1236) | T49 |
| 2026-11-23 | [`e1ef23e3dfd8`](https://github.com/trymirai/uzu/commit/e1ef23e3dfd8567a050d0bb3d3c798792b5299af) | `attention` | Faster ancestor attention (#1232) | T9 |
| 2026-11-26 | [`0d1501438613`](https://github.com/trymirai/uzu/commit/0d1501438613bc9122fa63c702959386c6688756) | `attention` | Attention: simpler split and tile policy (#1248) | T26 |
| 2026-11-26 | [`29b69adbcb53`](https://github.com/trymirai/uzu/commit/29b69adbcb53a52b100d290f9e2cbedf963c24a6) | `attention` |  perf(attention, MXU): sliding window optimizations (#1249) | T45, T47 |
| 2026-11-28 | [`6ab3f5718fb5`](https://github.com/trymirai/uzu/commit/6ab3f5718fb54d7d17da029d0eff115aad5c8d2c) | `attention` | perf(attention, simdgroup): sliding window optimizations (#1263) | T26, T45 |
| 2026-11-28 | [`a6aec1562689`](https://github.com/trymirai/uzu/commit/a6aec1562689ced7ca6c4446551f60c20ff1492e) | `model-architecture` | Remove moe (#1267) | T54 |
| 2026-12-01 | [`1586df16125b`](https://github.com/trymirai/uzu/commit/1586df16125b115ed1d0750a63ba6ff9c22d700f) | `hardware-backends` | vulkan on android | T59 |
| 2026-12-01 | [`1a65b7ceecc8`](https://github.com/trymirai/uzu/commit/1a65b7ceecc840a85c2fe0334ed37ec152fed1c0) | `quantization` | cpu trellis matmul reference and logits conformance test | T27 |
| 2026-12-01 | [`2aace1236ee6`](https://github.com/trymirai/uzu/commit/2aace1236ee60a521669db76de12801be505f173) | `model-architecture` | Ngram embeddings support (#1169) | T55 |
| 2026-12-01 | [`bfee0f5323f0`](https://github.com/trymirai/uzu/commit/bfee0f5323f031298fc210cbb6d447e781b8161f) | `quantization` | 2bit scalebias weights on the vulkan gemv | T28 |
| 2026-12-01 | [`e0a9693f3c87`](https://github.com/trymirai/uzu/commit/e0a9693f3c87209fb62e9cac32041badea7d01d6) | `attention` | QSA: wire block and runtime (#1241) | T49, T50 |
| 2026-12-01 | [`eaf044ebd8bb`](https://github.com/trymirai/uzu/commit/eaf044ebd8bb9a06c3382790951675d058017522) | `quantization` | vk trellis and 2-bit int8 kernels | T27, T28 |
| 2026-12-01 | [`ffe9c8f0802c`](https://github.com/trymirai/uzu/commit/ffe9c8f0802cacf161adbb1806117d1acb385e31) | `model-architecture` | ngram optimizations (#1239) | T55 |
| 2026-12-02 | [`01e1f6058d72`](https://github.com/trymirai/uzu/commit/01e1f6058d7278c624e03a7c2abd65f2cc02176f) | `hardware-backends` | vk qcom cooperative matrix | T58 |
| 2026-12-02 | [`06d0025fb72a`](https://github.com/trymirai/uzu/commit/06d0025fb72a7238b99916428b4e54da1f5f0a25) | `hardware-backends` | vk qcom cooperative matrix fp16 | T58 |
| 2026-12-02 | [`5fff521e0b26`](https://github.com/trymirai/uzu/commit/5fff521e0b269a5c29334f484ec1a333203239c4) | `hardware-backends` | native vk bf16 | T58 |
| 2026-12-02 | [`754a357430c6`](https://github.com/trymirai/uzu/commit/754a357430c614b1fb5a076bcbf566c4a2b4a0ce) | `hardware-backends` | vk fp16 tensorcore gemm | T58 |
| 2026-12-02 | [`a2b1831baf0b`](https://github.com/trymirai/uzu/commit/a2b1831baf0b98f4a1a5faabf635e7e0026a2567) | `tooling` | vk gpu timestamps | — |
| 2026-12-03 | [`653f7887b47d`](https://github.com/trymirai/uzu/commit/653f7887b47dd5f61cb49e458583bb598692e25e) | `speculative-decoding` | perf(metal): fuse GDN tree verification into one dispatch (#1298) | T23 |
| 2026-12-03 | [`83a6e20b427c`](https://github.com/trymirai/uzu/commit/83a6e20b427c5734654297f64be77cca3536f0c1) | `quantization` | quantized ngram (#1311) | T55, T57 |
| 2026-12-03 | [`cb91d1d5b672`](https://github.com/trymirai/uzu/commit/cb91d1d5b67268eceed51c988929d4fd4f3b5ac3) | `cpu-overhead` | Make server energy sampling opt-in and reuse IOReport subscriptions (#1308) | T52 |
| 2026-12-04 | [`0b8068ae20ea`](https://github.com/trymirai/uzu/commit/0b8068ae20ead69495b5f5739c0d52c651072bcc) | `attention` | Faster GDN norm-gate: one simdgroup per head (#1316) | T22 |
| 2026-12-04 | [`41d61a091af1`](https://github.com/trymirai/uzu/commit/41d61a091af1180c5a282cd95008814929044b39) | `quantization` | Route small-batch quantized matmuls to the int8 GEMM (#1312) | T14, T30 |
| 2026-12-04 | [`7c084b0a9081`](https://github.com/trymirai/uzu/commit/7c084b0a90817ecb18100cacf777699e0a1cd46c) | `model-architecture` | New MoE (#1272) | T54 |
| 2026-12-04 | [`8c591f0a24bf`](https://github.com/trymirai/uzu/commit/8c591f0a24bf4993f1f13a716aa101688c92a5a8) | `kernels` | Fix batch-2 split-K over-splitting after #1312 (#1314) | T33, T39 |
| 2026-12-04 | [`8ca4f1a6e805`](https://github.com/trymirai/uzu/commit/8ca4f1a6e8056529851386f9a267186740401aa0) | `speculative-decoding` |  Support DFlash speculation on gated-residual targets (#1313) | T8 |
| 2026-12-04 | [`a44485768afd`](https://github.com/trymirai/uzu/commit/a44485768afd8efa5540a016f52903aa84bd3612) | `kernels` | Fuse input RHT into the gated residual mix (#1315) | T12 |
| 2026-12-04 | [`cc0bd2249707`](https://github.com/trymirai/uzu/commit/cc0bd22497071eda75376c03dbf6ceca19a62176) | `model-architecture` | Ngram more overlap (#1329) | T55 |
| 2026-12-05 | [`173d7035f2b2`](https://github.com/trymirai/uzu/commit/173d7035f2b2c44efd0ba709072906a567ff1605) | `kernels` | batch input rows in full-precision GEMV (#1344) | T4 |
| 2026-12-05 | [`3decce6998aa`](https://github.com/trymirai/uzu/commit/3decce6998aa588643e2545e20ef2b3d8bd42df3) | `model-architecture` | Simplify megamoe (#1339) | T54 |
| 2026-12-05 | [`439ea816f343`](https://github.com/trymirai/uzu/commit/439ea816f343e7e923c61a55d0c6d5700d3d60e5) | `hardware-backends` | tune batched int8 vulkan gemvs | T58 |
| 2026-12-05 | [`6fbfa8ab5cf9`](https://github.com/trymirai/uzu/commit/6fbfa8ab5cf97dbf5dc7e1d604bf3248a8ebc789) | `hardware-backends` | unify vulkan matmul and tune gpu rooflines | T5, T58 |
| 2026-12-05 | [`877f28a15d8a`](https://github.com/trymirai/uzu/commit/877f28a15d8a3ee0d32b864b9950d19607650706) | `model-architecture` | Megamoe fix and simplification (#1340) | T54 |
| 2026-12-05 | [`96bd044d66bd`](https://github.com/trymirai/uzu/commit/96bd044d66bdf3e0ed1bb7de11b086255edadf03) | `model-architecture` | A tiny m5 max megamoe tune (#1333) | T54 |
| 2026-12-05 | [`e4b40ba88cc6`](https://github.com/trymirai/uzu/commit/e4b40ba88cc66d3633213448f7918abffd4212df) | `hardware-backends` | simplify vulkan runtime and command queue | T59 |
| 2026-12-06 | [`112c12356a82`](https://github.com/trymirai/uzu/commit/112c12356a82cc5ec6c3b5075f87f979ae0f59cd) | `graphs-compilation` | Small optimizations compilation (#1359) | T10, T33, T36, T43, T50, T53, T55 |
| 2026-12-06 | [`11d4db65145d`](https://github.com/trymirai/uzu/commit/11d4db65145dee524134ddf1a32f1678c6d1ceee) | `quantization` | Slop S quant moe (#1355) | T27 |
| 2026-12-07 | [`284e991681c5`](https://github.com/trymirai/uzu/commit/284e991681c5c8733e513d3c9b5a060a5f100bd8) | `kernels` | Slop prefill opts (#1360) | T54, T55 |
| 2026-12-07 | [`c2cc3240ff13`](https://github.com/trymirai/uzu/commit/c2cc3240ff1375d3a7b3fdbfca8c714ce5500af7) | `hardware-backends` | complete vulkan batches as each finishes | T59 |
| 2026-12-07 | [`dbdb823cee65`](https://github.com/trymirai/uzu/commit/dbdb823cee6532799abe1cd49b5cbe26a7934c37) | `hardware-backends` | use emulated bf16 on powervr | T58 |
| 2026-12-07 | [`eb71de5cb015`](https://github.com/trymirai/uzu/commit/eb71de5cb015e9d293951425ae355139ddc00d54) | `hardware-backends` | add vulkan QSA indexer and sparse attention | T49 |
| 2026-12-08 | [`00c6bb7a9f7b`](https://github.com/trymirai/uzu/commit/00c6bb7a9f7be8a8d7adbcfcc1814e3113a19f18) | `attention` | Skip padded rows in sparse AttentionMatrix (#1390) | T49 |
| 2026-12-08 | [`068b881f9a5a`](https://github.com/trymirai/uzu/commit/068b881f9a5a9f6484225211caa05ccc59ce11e2) | `attention` | Drop a sparse attention barrier and ConvStateAdvance (#1387) | T16, T23, T49 |
| 2026-12-08 | [`76e4a934374d`](https://github.com/trymirai/uzu/commit/76e4a934374dbe09bdadddfd1f2269a7c2529466) | `hardware-backends` | add vulkan MoE kernel | T58 |
| 2026-12-08 | [`8f474f1de6f2`](https://github.com/trymirai/uzu/commit/8f474f1de6f27d637a02986ad0c518e9fab93b4b) | `speculative-decoding` | Double in-flight simdgroups in TreeVerify (#1389) | T23 |
| 2026-12-08 | [`d6560bd82c03`](https://github.com/trymirai/uzu/commit/d6560bd82c03d0f51777ac27e3e8d0812c4648d4) | `quantization` | Support new qwen4 s quant (#1395) | T3 |
| 2026-12-09 | [`58db7cb86239`](https://github.com/trymirai/uzu/commit/58db7cb8623925ea49fb854aa3e8a7355e6e1f91) | `attention` | chunked GDN prefill from 96 rows (#1402) | T5 |
| 2026-12-09 | [`a672c307479c`](https://github.com/trymirai/uzu/commit/a672c307479c32c73313b0ddafcb91a8a4d9c42d) | `speculative-decoding` |  Write GDN out_proj input from TreeVerify (#1388) | T23 |
| 2026-12-09 | [`cb2b8dc91980`](https://github.com/trymirai/uzu/commit/cb2b8dc91980f25a804c0ede07d9696b9e8d270c) | `model-architecture` | Ngram interleaved layout (#1368) | T55 |
| 2026-12-09 | [`db288a2d631f`](https://github.com/trymirai/uzu/commit/db288a2d631f5b4b00929ee891cf373f512b899a) | `hardware-backends` | update mtl-rs to 0.5.4 (#1400) | T15 |
| 2026-12-09 | [`fae990aa9557`](https://github.com/trymirai/uzu/commit/fae990aa9557e72efc6f0cbc2d1e3fa1fe59ae44) | `hardware-backends` | tune vulkan limits | T58 |
| 2026-12-10 | [`730cb0f2e677`](https://github.com/trymirai/uzu/commit/730cb0f2e677d6c7941d5a9a79067a2c7eead59c) | `quantization` | Keep W8 ScaleBias corrections in FP32 on Metal (#1418) | T3, T14 |
| 2026-12-10 | [`858e82a93f43`](https://github.com/trymirai/uzu/commit/858e82a93f43976ea9fd8e34b8c8a23dd707ad9d) | `sampling-output` | perf(topk): bitonic merge sort and remove the slice tail (#1416) | T50 |
| 2026-12-10 | [`d75674373ff7`](https://github.com/trymirai/uzu/commit/d75674373ff721e98c8650c0368cc68f2f45304b) | `speculative-decoding` | perf(confidence-head): faster pools rank, tree attention, short-K GEMM (#1417) | T9 |
| 2026-12-10 | [`f12a03d142c0`](https://github.com/trymirai/uzu/commit/f12a03d142c072707bad4751f16548a75bcb577b) | `quantization` | Unify FP32 Hadamard epilogues across Metal matmul (#1425) | T12 |
