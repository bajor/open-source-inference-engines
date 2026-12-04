# unpolar: what an optimization must do to matter

unpolar is the owner's open-source, privacy-preserving Safari extension and
Apple app (website <https://bajor.github.io/unpolar/>). It runs a small basal
decision model on the device to decide, item by item, whether content matches a
filter the user wrote. This file is the only input for rating techniques: do not
fetch the unpolar repositories during a run.

Source: the public architecture repository `et/unpolar/unpolar-architecture`
(Entire) at commit `7d286c8` (2026-12-03). Keys such as D30 or M27i point into
it (list at the end). Units as the sources state them: MB = 10^6 bytes,
MiB = 2^20 bytes. If this file is more than a month older than the run, say so
in the final message and suggest refreshing it from that repository in a
separate commit.

## The workload

- One call decides one item (a post) for the single active filter of the
  page's domain: 0 or 1 question per item (D30 §30.5, A45).
- **Nothing is generated.** One forward pass over the prompt, then a float32
  softmax over the option-code logits at the last position, calibrated with a
  temperature (D30 §30.4, R20 §3.4). Decode speed, sampling and speculative
  decoding are irrelevant.
- Prompt: chat template, system message and the item text (`State:`) are
  decoded once per item; the question continues from a copy of that state made
  with `llama_memory_seq_cp` (D30 §30.5 item 5). Template + system + `State:`
  header: 37 tokens; one filter's question with options: 38 to 60 tokens in
  English, 45 to 80 in Polish (M24). At `n_ctx` 1,024 the longest English prompt
  is 957 `pico-t` tokens (M26-7).
- Batch size 1: one sequence per `llama_decode`, `n_seq_max` 2 (the state and
  one question), one item at a time on a serial executor (D30 §30.2-30.3).
- Cost model: `item_ms = state_prefill(S) + N × c`, c ≈ 170 ms per question
  (M24R §8). On the floor iPhone one filter takes 1,339 ms (M27i), mostly state
  prefill. **Prefill at batch 1 on the CPU is what to speed up.**
- Probabilities are cached per item, question and model, so revisits cost
  nothing (D30 §30.5).

## The model

| Variant | Facts | Role |
| --- | --- | --- |
| `basal-omni-pico` | 0.8B parameters, from Qwen3.5-0.8B-Base, GGUF arch `qwen35`: 24 layers, 18 Gated DeltaNet (linear attention, recurrent state) and 6 full attention, hidden 1,024, tied embeddings, vocabulary 248,320; Q8_0 GGUF 811,843,104 bytes (D30 §30.1, R20) | Mac |
| `pico-t` | Same weights with the vocabulary trimmed to 40,000 tokens; Q8_0 GGUF 575,619,136 bytes (M24) | iPhone and iPad |

- Quantization: **Q8_0 only**. Allowed derivations are none, vocabulary trim and
  a distilled student (D20 MODEL-04); lower-bit quantization is not allowed.
- Numerics: every probability must stay within **0.01** of its reference
  (MODEL-05); the cross-platform difference already uses 9.675e-03 of it, and
  `n_ubatch` 64 vs 128 moves readouts by 1.781e-03 (M27i).
- Artifact size caps: **600 MB on iOS**, 900 MB on macOS (D29 §29.3).
- Only basal models and derivatives with the same architecture, tokenizer family
  and prompt format (D02 REQ-BASAL-MODELS).

## The runtime and where it runs

- Inference runs in the **Safari web extension's native handler** (an app
  extension) on every platform: content script → background →
  `sendNativeMessage` → handler. The containing app does not run inference
  (D30 §30.1-30.2).
- Engine: `BasalRuntime` (Swift, repository `et/unpolar/unpolar-inference`) on
  **llama.cpp b12110**, built from source as static XCFrameworks with
  `GGML_BLAS=ON` (Apple Accelerate) (D30 §30.2).
  - **iOS and iPadOS: `GGML_METAL=OFF`, CPU only.** Linking Metal costs 74 to
    76 MB even with no GPU layers; on the iPad Metal returned no first logits;
    Core ML GPU units reached 124 to 187 MB and ran slower than the CPU (M24,
    D30 §30.1).
  - **macOS: Metal on**, all layers and the KV cache on the GPU; a CPU build is
    the reference it must beat at p95 within 730 MB and 0.01 (D30 §30.4).
- Envelope: memory-mapped weights (`load_mode = MMAP`), no weight repacking
  (`use_extra_bufts = false`), `kv_unified` on, 4 threads; iOS `n_ctx` 1,024,
  `n_batch` 512, `n_ubatch` 64 or 128; Mac `n_ctx` 2,048, `n_batch`/`n_ubatch`
  512 (D30 §30.3-30.4).
- Not used: Neural Engine, Core ML and MLX (no export for Gated DeltaNet; MLX
  wires weights), Foundation Models, and **JavaScript, WebGPU or WASM inference
  in the extension**, rejected for R1 and reopenable only with a measurement on
  the floor iPhone (D29 §29.2, D30 §30.3, D18).
- License: every input must be usable "without asking anybody": llama.cpp
  (MIT) and basal (Apache-2.0) are approved (D14).

## Devices

| Role | Device | Chip, RAM | OS |
| --- | --- | --- | --- |
| Floor iPhone | iPhone Air | A19, 12 GB | iOS 27.2 |
| Floor iPad | iPad Air 11-inch M3 | M3, 8 GB | iPadOS 26.6.2 |
| Floor Mac | MacBook Air M4 | M4, 16 GiB | macOS 26.5.2 |

The App Store gate admits iPhone 15 Pro and later, M1 and later iPads and arm64
Macs; deployment target 26.0 (D29 §29.5).

## Budgets and today's numbers

- iOS handler memory limit: 188,743,680 bytes (180 MiB), enforced by the kernel
  (D29 §29.2). **Peak cap: 130 MB on iOS**, 730 MB on macOS, read as the
  kernel's `phys_footprint` peak over three fresh processes (D29 §29.2, §29.8).
- Floor iPhone today (`pico-t`, `n_ctx` 1,024): peak **118.93 MB at `n_ubatch`
  64** (11.1 MB margin); 127.68 MB at `n_ubatch` 128 (2.32 MB margin, 13% faster)
  (M27i).
- iOS ledger, 122.8 MB in total (D29 §29.4): recurrent state 40.4, vocabulary
  14.7, KV cache 12.6 (only the 6 attention layers), allocator 10.0, compute
  buffer 9.9, mapped weights 1.0, output 0.3, Accelerate scratch 26.9
  (transient), product 7.0.
- Latency on the floor iPhone (M27i, M27e): 1,339 ms for one filter (fresh
  process); sustained loops are 1.30 to 1.37 times slower; a warm process is
  about 14% faster than a fresh one; the iPhone takes 1.26 to 1.30 times the
  iPad and about 1.65 times the Mac. Per question c ≈ 164 to 196 ms on the iPad.
- Energy and thermals: 30.8 battery points per hour in a saturated loop;
  `thermalState` reached `fair` at 600 s and `serious` at 1,890 s (M27e).
- Mac: footprint 330.6 MB against the 730 MB cap; Metal (partial graph) was 1.5
  times faster than a Metal-free build (M24).
- Unset so far: per-item latency p95 budget, model load time, CPU seconds per
  100 items (D29 §29.9, SB).

## Excluded on purpose

- Server or off-device inference (REQ-LOCAL-INFERENCE, REQ-NO-COLLECTION).
- Weight repacking in memory, `mlock`, turning off memory mapping, more than one
  sequence per `llama_decode`, a saved sequence state on iOS (PERF-08, D30
  §30.2).
- Shortening the item text or a question, or skipping a filter for speed
  (REQ-RUNTIME-PROMPTS).
- Models that are not basal-derived; quantization below Q8_0.

## How to rate a technique

Rate **wysoka** (high), **częściowa** (partial) or **brak** (none) and give the
deciding fact. Apply these questions in order:

1. **Does it act on what unpolar runs?** Batch-1 prefill on an ARM CPU with
   Accelerate (iOS) or Metal (Mac), in llama.cpp/ggml, for the `qwen35` hybrid
   (Gated DeltaNet recurrent state plus 6 attention layers), Q8_0 weights,
   prompts up to about 1,000 tokens. Decode, sampling, speculative decoding,
   multi-GPU, serving, batching many users, datacenter GPUs and training: **brak**.
2. **Can it reach the iPhone?** iOS is CPU-only, in an app extension, without
   environment variables, statically linked, inside 130 MB. A Metal-only or
   Mac-only gain is at most **częściowa** (it helps the Mac build).
3. **Does it respect the rules?** Q8_0, readouts within 0.01, mapped weights,
   no repacking, MIT/Apache-compatible code. Breaking a rule makes it **brak**
   unless the gain is large enough to argue for changing the rule; say so.
4. **Is the gain measurable where it counts?** Time per item on the floor
   iPhone, or memory margin under 130 MB (11.1 MB today). Memory savings count
   when they create margin: for example 8.94 MB off the 138.94 MB iPad case at
   `n_ctx` 2,048 would allow longer windows (inferred from M24, M26-7). Known
   targets: the 14.7 MB vocabulary, the 26.9 MB Accelerate scratch, the 40.4 MB
   recurrent state, the 10 MB allocator.
5. **Wysoka** when it is in, or can be ported to, llama.cpp's CPU path for ARM
   and speeds up batch-1 prefill or cuts peak memory without breaking a rule.
   **Częściowa** when only the Mac benefits, the gain is small or indirect, it
   needs an unproven route (JavaScript/WebGPU, Core ML, ANE), or it needs a
   model or rule change.

Examples (illustrative):

- *Wysoka:* an ARM64 kernel that makes Gated DeltaNet prefill 20% faster without
  new buffers: it shortens state prefill on the floor iPhone, adds no memory and
  is MIT code that can move with the llama.cpp pin.
- *Częściowa:* 8-bit KV cache: only the 6 attention layers hold KV (12.6 MB), so
  it saves about 6 MB at `n_ctx` 1,024; useful only for a longer context and it
  adds numerical drift that must stay within 0.01.
- *Brak:* speculative decoding (nothing is generated), continuous batching (one
  item at a time), WebGPU kernels in the browser (rejected route for R1, GPU
  forbidden on iOS).

Name the concrete next step in the report when the rating is not **brak**: what
to port or change in llama.cpp or `BasalRuntime`, and what to measure on the
floor iPhone (three fresh processes, peak footprint, ms per item, readouts
within 0.01).

## Source keys

Paths in `docs/` of `et/unpolar/unpolar-architecture`: D02
`02-product-business-architecture.md`, D14 `14-licensing-strategy.md`, D18
`18-risks-and-unknowns.md`, D20 `20-enforcement.md`, D29
`29-device-performance.md`, D30 `30-inference-placement.md`, R20
`research/2026-11-20-basal-on-apple-devices.md`, A45
`adr/0045-one-filter-per-domain.md`, SB `specs/budgets.example.yaml`.
Measurements in `measurements/<dir>/index.md`: M24
`2026-11-24-decision-runtime-spike` (M24R is its `REPORT.md`), M26-7
`2026-11-26-33-7-prompt-fit`, M27i `2026-11-27-floor-iphone`, M27e
`2026-11-27-33-8-energy`.
