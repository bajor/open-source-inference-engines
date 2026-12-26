---
name: inference-engine-analysis
description: Analyze the next inference engine from the open-source-inference-engines catalog queue. Reviews the engine's whole mainline git history commit by commit, finds every inference optimization trick, and writes a detailed Polish report (English technical terms) with commit links, an SVG figure per technique, transfer notes for other engines and an unpolar fit rating. Adds the techniques that fit unpolar to the site's unpolar page, checks the engine off in analyses/README.md, commits to main and pushes. Use whenever the user asks to analyze the next engine, continue or run the engine analyses, says "przeanalizuj kolejny silnik", "następny engine", "kolejna analiza", or names a catalog engine to analyze for optimizations, even without naming this skill.
---

# Inference engine analysis

One run analyzes one engine of the catalog in `bajor/open-source-inference-engines`
and publishes the result. The owner asked for:

- every mainline commit of the engine reviewed, and every inference optimization
  trick it contains described in detail: what it does, how, with links to the
  commits, and how another engine could apply it;
- each technique rated for **unpolar**, the owner's on-device project, on every
  target platform (iOS, macOS, Windows, Linux, Android, popular browsers), against
  the hard data in [references/unpolar.md](references/unpolar.md), and the
  fitting ones added to the site's page "Optymalizacje pasujące do unpolar";
- an SVG figure that explains each technique visually;
- all notes in Polish, keeping the English technical terms Polish engineers use;
- the queue: take the next engine, check it off when done, commit straight to
  `main` and push. Direct commits are the owner's explicit choice for this skill;
  do not open a pull request.

The report is a reference the owner will learn from and later publish as a
subpage of the catalog site, so accuracy beats volume: a claim that a commit
cannot back does more harm than a missing one.

## Ground rules

- **Evidence first.** Every technique cites the commits that introduced and
  changed it. Numbers (speedups, memory, tokens/s) come only from commit
  messages, pull requests or benchmark files, quoted with their source,
  hardware and model. Write "Commity i PR nie podają pomiarów." when there are
  none. Mark your own reasoning as such ("Interpretacja: ...").
- **Language.** Prose in Polish; technical terms stay English (`prefill`,
  `KV cache`, `continuous batching`, `kernel fusion`, `throughput`); explain a
  non-obvious term in Polish at first use. Quote commit and PR text in the
  original English. File names, identifiers and code stay as they are.
- **Paths.** Run every command from the root of the catalog clone (default
  `~/open-source-inference-engines`; clone `git@github.com:bajor/open-source-inference-engines.git`
  there if it is missing). The engine's clone and work files live in
  `~/.cache/inference-engine-analysis/<owner>--<name>/`, never in the catalog
  repository and never in `/tmp` (RAM-backed on this machine).

## 1. Prepare the catalog repository

1. `git status --short --branch` must show `main` with no changes outside
   `analyses/`. Changes inside `analyses/` are an interrupted run: resume it
   (see "Resuming"). Other changes belong to someone else: stop and report.
2. `git pull --ff-only origin main`.

## 2. Pick the engine

```bash
python3 scripts/analyses.py next            # or: next --repo OWNER/NAME when the user named one
```

It creates `analyses/README.md` from the catalog if it is missing, adds engines
new to the catalog, and prints JSON: `engine` (name, repo, category, report
path, figures directory) and `pending`. `"engine": null` means the queue is
done: say so and stop. Read the engine's catalog entry in
`data/engines/<category>.toml` for context.

## 3. Fetch and triage the history

```bash
python3 scripts/commit_history.py clone OWNER/NAME
python3 scripts/commit_history.py triage OWNER/NAME
```

If the clone fails because the repository is gone or private, run
`python3 scripts/analyses.py skip OWNER/NAME --reason "<powód po polsku>"`,
then go to step 10 with the queue change only.

`triage` writes `commits.tsv` (one row per mainline commit: a squash commit or
a merged pull request diffed against its first parent) and prints a summary
whose numbers go into the report header. Columns: `sha`, `date`, `status`
(`review`, or `skip:no-code` for docs/CI/tests-only changes, `skip:empty`),
`signals` (`W` performance words, `H` hot-path files, `-` none; hints for
ordering, never verdicts), `subject`, `dirs(files)`.

## 4. Review every commit

Read every `review` row's subject and directories and decide whether the commit
can change inference performance: speed (latency, throughput, prefill, decode),
memory, startup or load time, binary size, energy, or numerical precision traded
for speed. Enabling a new backend or hardware path counts; features, model
support, refactors and fixes without a performance intent do not. When unsure,
include it.

Save the verdicts in `~/.cache/inference-engine-analysis/<slug>/candidates.tsv`
(`sha`, `category` from [references/taxonomy.md](references/taxonomy.md),
one-line reason), so an interrupted run can resume and the report's appendix
can be built from it.

Up to about 1,500 `review` rows: read them yourself. More: split the rows into
chunks of about 1,000 and give each chunk to a subagent (brief below); you
still own the merged result. Every `review` row must be read by someone.

## 5. Read the candidates in depth

```bash
python3 scripts/commit_history.py show OWNER/NAME SHA
```

prints the evidence for one commit: the message, the pull request GitHub
associates with it (title, description, often with benchmarks), the changed
files and the code diff without docs, tests, CI and lockfiles, cut at 400
lines (read more with `git -C <clone> show SHA -- <path>`). For the current
code of a file: `git -C <clone> show refs/remotes/origin/HEAD:<path>`.

Read in depth every candidate when there are up to about 150. Beyond that,
read for each category: the commits that introduce a mechanism, those that
report measurements, reverts and regressions, and the largest refinements;
aim for 100 to 300 deep reads in total. For many categories, give each
category's candidates to a subagent that writes notes to
`~/.cache/inference-engine-analysis/<slug>/notes/<category>.md`.

Subagent briefs (adapt the numbers; keep at most about 8 subagents per phase):

- *Triage:* "Engine <name> (<repo>). Read rows <a>-<b> of <commits.tsv path>.
  For every `review` row decide whether the commit can change inference
  performance (speed, memory, startup, binary size, energy, precision traded
  for speed; new backends count). Return TSV lines `sha<TAB>category<TAB>reason`
  for those that can, with category ids from <taxonomy.md path>; include
  doubtful ones with `?` in the reason. Do not skip rows."
- *Deep read:* "Engine <name> (<repo>), category <id>. For each SHA in <list>
  run `python3 scripts/commit_history.py show <repo> <sha>` from
  <catalog clone>. Write notes to <path>: each distinct technique with its
  commits (full SHA and role: introduced, refined, reverted), the mechanism, the
  numbers the commit or PR states (quoted, with source) and trade-offs. Mark
  your inferences as such. Do not invent numbers or SHAs."

## 6. Group into techniques and rate each for unpolar

Group the deep-read commits into techniques: one technique is one mechanism
(for example "paged KV cache" or "fused RMSNorm + quantize kernel"), however
many commits built it. Number them `T1`, `T2`, ... in order of importance for
this engine.

Rate every technique for unpolar as **wysoka**, **częściowa** or **brak** with
the decision rules in [references/unpolar.md](references/unpolar.md), citing the
profile's facts (for example "pik 130 MB na iOS"). Do not fetch the unpolar
repository: the reference is the input.

## 7. Draw a figure for every technique

Each technique gets `analyses/<slug>/t<n>.svg`: a hand-written SVG that makes
the mechanism visible (before and after, data flow, memory layout or timeline).
Follow [references/figures.md](references/figures.md), render each figure to
PNG and look at it before using it.

## 8. Write the report

Write `analyses/<slug>.md` with the structure and the technique section in
[references/report-template.md](references/report-template.md). Every
technique heading is `### T<n>. <title>` in plain text, because the unpolar page
links to it by its anchor. Link commits as
``[`<12 hex>`](https://github.com/OWNER/NAME/commit/<full sha>)``.

## 9. Add the fitting techniques to the unpolar page

For every technique rated **wysoka** or **częściowa**, append to
`analyses/unpolar.toml` (create it if missing):

```toml
[[optimization]]
engine = "OWNER/NAME"
technique = "T3. <exactly the heading text after ### >"
fit = "high"        # wysoka = "high", częściowa = "partial"
reason = "<one or two Polish sentences: why it fits unpolar, with the deciding fact>"
commits = ["<full 40-hex SHA>", "..."]  # the technique's key commits, all cited in the report
```

The reason may not contain `| < > ` \ [ ]` and is at most 300 characters.

## 10. Verify, check off, commit, push

```bash
python3 scripts/commit_history.py verify OWNER/NAME analyses/<slug>.md
python3 scripts/analyses.py done OWNER/NAME --head <HEAD sha from triage>
make check
GITHUB_TOKEN=$(gh auth token) make online
```

`verify` fails on a commit link that names no commit of the engine or whose
text does not match its SHA; fix the report, never the check. It lists links to
other repositories, which you check by hand. `make check` validates the queue,
the figures (safe SVG), the report's figure links and every unpolar entry
against its report. `make online` runs the catalog's GitHub check that CI runs
on every push to `main`. If it fails for a reason unrelated to the analysis,
commit but do not push, and report the blocker.

Then commit only the analysis files and push:

```bash
git add analyses/
git commit -m "Analyze <Name>'s optimization history" -m "<N> mainline commits up to <short HEAD>: <candidates> performance-related, <deep> read in full, <T> techniques, <U> fitting unpolar."
git push origin main
```

If the push is rejected because `main` moved, `git pull --rebase origin main`,
rerun `make check`, and push again. Never use `--no-verify` or force-push.

Finish with a short Polish summary for the owner: the engine, the counts, the
three most valuable techniques, the unpolar entries added, and anything left
unchecked (for example links to other repositories).

## Resuming an interrupted run

Changes under `analyses/` and files in `~/.cache/inference-engine-analysis/<slug>/`
are the previous run's work. `analyses.py next` returns the same engine because
it is still unchecked. Reuse `commits.tsv`, `candidates.tsv` and `notes/` when
`triage`'s HEAD has not changed; otherwise re-run triage and review only the
new rows.

## Re-analyzing an engine

`next --repo OWNER/NAME` picks a checked engine again. Review the rows newer
than the HEAD recorded in `analyses/README.md`, extend the report and its
appendix, and run `done` again with the new HEAD.
