# Report template

The report is Polish prose with English technical terms. Keep the section
headings below exactly (a later site build will rely on them) and fill every
section; write "Brak." where a section has nothing to say, never drop it.
Placeholders are in `<angle brackets>`; the example technique shows the
expected depth and tone, with illustrative content and fake SHAs that must
never appear in a real report.

````markdown
# <Name>: optymalizacje inference w historii commitów

| | |
| --- | --- |
| Repozytorium | [<owner/name>](https://github.com/<owner/name>) |
| Kategoria w katalogu | <category title> |
| Przeanalizowany HEAD | [`<12 hex>`](https://github.com/<owner/name>/commit/<full sha>) z <YYYY-MM-DD> |
| Historia | <first date> – <last date>: <N> commitów w historii głównej (first-parent) |
| Przegląd | <review> przejrzanych po opisie, <skipped> pominiętych automatycznie (tylko docs, CI, testy), <candidates> związanych z wydajnością, <deep> przeczytanych w całości |
| Data analizy | <YYYY-MM-DD> |

## Najważniejsze wnioski

3–7 punktów: techniki, które najbardziej zmieniły wydajność tego silnika, po
jednym zdaniu z odnośnikiem do sekcji techniki.

## Architektura w skrócie

Tyle architektury, ile trzeba, żeby zrozumieć techniki: co silnik uruchamia,
gdzie jest hot path (pętla prefill/decode, kernele, scheduler, ładowanie
modelu), na jakim sprzęcie, w jakim języku.

## Przydatność dla unpolar

| Technika | Ocena | Dlaczego |
| --- | --- | --- |
| [T1. <tytuł>](#t1-<anchor>) | wysoka / częściowa / brak | jedno zdanie z rozstrzygającym faktem z profilu unpolar |

## Oś czasu optymalizacji

Okresy (np. kwartały) z głównym kierunkiem prac i kluczowymi commitami.

## Techniki

### T1. <Tytuł techniki zwykłym tekstem>

(sekcja techniki według wzoru niżej; techniki T1, T2, ... od najważniejszej)

## Ślepe zaułki i regresje

Optymalizacje wycofane, zastąpione albo naprawiane po regresji: co próbowano,
dlaczego wycofano (cytat z commita lub PR), czego to uczy.

## Lekcje dla innych silników

Wzorce, które się uogólniają, od największej spodziewanej wartości; przy
każdym: dla jakich silników (serwerowe GPU, lokalne CPU, mobilne,
przeglądarkowe) i pod jakimi warunkami.

## Metodologia i ograniczenia

- Historia główna (`git log --first-parent`) do HEAD `<12 hex>`; jednostką jest
  commit squash albo zmergowany pull request.
- Pominięte automatycznie: <skipped> commitów zmieniających tylko docs, CI lub
  testy. Pozostałe <review> przejrzane po opisie i katalogach.
- Przeczytane w całości (diff i opis PR): <deep> z <candidates> kandydatów;
  reszta kandydatów jest w tabeli niżej bez opisu techniki.
- Czego analiza nie obejmuje (np. vendorowany kod, squashowane wydania,
  pomiary niepowtórzone przez autora analizy).

## Wszystkie commity związane z wydajnością

| Data | Commit | Kategoria | Opis (z commita) | Technika |
| --- | --- | --- | --- | --- |
| <YYYY-MM-DD> | [`<12 hex>`](https://github.com/<owner/name>/commit/<full sha>) | `<category>` | <subject, English, without the characters \| < >> | T1 / — |
````

If the table would pass about 1,500 rows, list every commit tied to a technique
and, per category, a count of the rest, and say so in "Metodologia i
ograniczenia".

## Technique section

Every technique follows this shape. Headings are plain text: no backticks,
links or emphasis, because the unpolar page and the summary table link to
their anchors (GitHub's rule: lowercase, drop punctuation, spaces to hyphens).

````markdown
### T3. Prefix caching w radix tree

![T3: Prefix caching w radix tree](<owner>--<name>/t3.svg)

| | |
| --- | --- |
| Kategoria | `kv-cache` |
| Commity | [`0a1b2c3d4e5f`](https://github.com/acme/engine/commit/0a1b2c3d4e5f60718293a4b5c6d7e8f901234567) wprowadzenie, [`1b2c3d4e5f60`](https://github.com/acme/engine/commit/1b2c3d4e5f60718293a4b5c6d7e8f9012345678a) eviction LRU |
| PR | [#1234](https://github.com/acme/engine/pull/1234) |
| unpolar | **częściowa**: stan wspólny dla filtrów już jest (`llama_memory_seq_cp`), zysk tylko przy powtarzanym prefiksie między elementami |

**Problem.** Każde zapytanie z tym samym system promptem liczyło jego
`prefill` od nowa; przy 2k tokenach prefiksu to większość czasu do pierwszego
tokenu (TTFT).

**Mechanizm.** Bloki KV cache trafiają do radix tree kluczowanego tokenami.
Nowe zapytanie schodzi po drzewie, dopóki tokeny się zgadzają, i reużywa te
bloki; liczy tylko resztę promptu. Licznik referencji chroni bloki w użyciu,
a eviction LRU zwalnia liście, gdy brakuje pamięci (`engine/cache/radix.py`,
`RadixCache.match_prefix` w HEAD).

**Efekt.** PR #1234: "TTFT drops from 410 ms to 95 ms for 2k-token shared
prompts on A100, Llama-3-8B". Interpretacja: zysk rośnie z długością
wspólnego prefiksu i znika bez niego.

**Koszty i ograniczenia.** Pamięć na drzewo i metadane bloków; trafienia
wymagają identycznej tokenizacji prefiksu; eviction może wyrzucić prefiks,
który zaraz wróci.

**Jak przenieść do innych silników.** Wymaga stronicowanego KV cache (bloki o
stałej wielkości) i deterministycznej tokenizacji. Kroki: indeks bloków po
hashu ciągu tokenów, licznik referencji, eviction. Silniki lokalne z jednym
użytkownikiem zyskują na długich system promptach i historii czatu.

**Przydatność dla unpolar.** Częściowa. unpolar dekoduje stan elementu raz i
kopiuje go dla pytania (`llama_memory_seq_cp`), więc reużycie w obrębie
elementu już ma; prefiks wspólny między elementami (szablon i system prompt,
37 tokenów) jest krótki, a zapisany stan sekwencji na iOS jest zabroniony
(PERF-08). Warto zmierzyć tylko reużycie szablonu bez zapisu stanu na dysk.
````

The example's SHAs, PR and numbers are invented to show the format: never copy
them. Real SHAs must pass `commit_history.py verify`.
