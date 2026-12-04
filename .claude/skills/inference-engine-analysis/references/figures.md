# Figures: one SVG per technique

Each technique in a report gets `analyses/<owner>--<name>/t<n>.svg`, embedded
under its heading as `![T<n>: <title>](<owner>--<name>/t<n>.svg)`. A figure
should let a reader grasp the mechanism in a few seconds, before reading the
text: show what changes, not decoration.

## Pick a layout that matches the mechanism

- **Before and after**: two panels, "Bez <techniki>" and "Z <techniką>", same
  scale, so the saved work or memory is visible as a difference in area.
- **Timeline**: lanes per resource (CPU threads, GPU, prefill and decode, host
  and device) on a shared time axis; for overlap, pipelining and async work.
- **Memory layout**: stacked bars or blocks with sizes; for caches, paging,
  quantization and buffer reuse.
- **Data flow**: boxes and arrows from input to output; for fusion (fewer
  boxes and memory round trips), routing and scheduling.

## Rules

- Hand-written SVG 1.1 with `xmlns="http://www.w3.org/2000/svg"`, a `viewBox`
  and matching `width` and `height` (960 wide, 360 to 640 high), so GitHub and
  the site show it at its size and scale it down on narrow screens.
- A first child `<title>` with the technique heading and a `<desc>` with one or
  two sentences describing the figure (screen readers and search use them).
- A full-size white background (`<rect width="960" height="…" rx="12"
  fill="#ffffff"/>`) so the figure stays readable in dark mode.
- Text in Polish with English technical terms, at least 12 px, sans-serif
  (`-apple-system, Segoe UI, Helvetica, Arial, sans-serif`; code in
  `ui-monospace, SFMono-Regular, Menlo, monospace`). A one-line takeaway at the
  top, 20 px, states what the figure shows ("Wspólny prefiks liczony raz").
- Colors with labels, never color alone: text `#1f2328`, secondary `#57606a`,
  boxes `#f6f8fa` with stroke `#d0d7de`, before or cost `#cf222e`, after or
  gain `#1a7f37`, highlight `#0969da`, warning `#9a6700`.
- Numbers only from the report's evidence. Proportions that only illustrate say
  "schematycznie" in the figure.
- Nothing that runs or loads: no `<script>`, `<foreignObject>`, event handler
  attributes, external images, fonts or links, `url()` other than `url(#id)`,
  DOCTYPE or ENTITY declarations. `make check` rejects them, because the site
  will serve figures from its own origin. Keep a figure under about 30 KB.

## Skeleton

```svg
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 420" width="960" height="420" role="img" aria-labelledby="title desc">
  <title id="title">T3. Prefix caching w radix tree</title>
  <desc id="desc">Bez cache każde zapytanie liczy prefill całego promptu; z radix tree wspólny prefiks jest liczony raz.</desc>
  <defs>
    <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
      <path d="M0,0 L10,5 L0,10 z" fill="#57606a"/>
    </marker>
  </defs>
  <rect width="960" height="420" rx="12" fill="#ffffff"/>
  <text x="32" y="44" font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif" font-size="20" font-weight="600" fill="#1f2328">Wspólny prefiks liczony raz</text>
  <!-- panels, boxes, arrows: <line ... marker-end="url(#arrow)"/> -->
</svg>
```

## Look at every figure before using it

Render it to PNG outside the repository and open the PNG with the Read tool:

```bash
CHROME=$(ls -d ~/.cache/ms-playwright/chromium-*/chrome-linux64/chrome | head -1)
"$CHROME" --headless --disable-gpu --no-sandbox --hide-scrollbars \
  --window-size=960,420 --screenshot="$HOME/.cache/inference-engine-analysis/<slug>/t3.png" \
  "file://$PWD/analyses/<slug>/t3.svg"
# or, without Chromium: magick analyses/<slug>/t3.svg ~/.cache/inference-engine-analysis/<slug>/t3.png
```

Use the figure's own height in `--window-size`. Fix and render again until no
text is clipped or overlapping, every arrow meets the box it means, labels are
legible at the rendered size, and the takeaway matches the report's text.
