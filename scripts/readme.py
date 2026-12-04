"""Render the generated catalog section of README.md."""

import re
from collections import Counter
from urllib.parse import unquote

from catalog import Catalog, Category, Engine, ExcludedProject, heading_anchor

START_MARKER = "<!-- catalog:start -->"
END_MARKER = "<!-- catalog:end -->"
GITHUB_URL = "https://github.com"
NOT_INCLUDED_TITLE = "Projekty spoza katalogu"
CRITERIA_TITLE = "Kryteria włączenia"  # hand-written section of README.md
# ATX heading ("## Title", optional closing hashes) and code fence (``` or ~~~).
HEADING_PATTERN = re.compile(r" {0,3}#{1,6}[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*")
# A backtick fence opens only when no backtick follows in its info string.
FENCE_PATTERN = re.compile(r" {0,3}(`{3,}(?=[^`]*$)|~{3,})")
# A closing fence carries no info string, only optional trailing spaces.
CLOSING_FENCE_PATTERN = re.compile(r" {0,3}(`{3,}|~{3,})[ \t]*")
# In-page link target, without an optional link title.
INTERNAL_LINK_PATTERN = re.compile(r"\]\(#([^)\s]*)")
# GitHub builds anchors from rendered text, so headings stay plain: no inline
# Markdown whose rendering would change the anchor.
INLINE_MARKUP_CHARS = frozenset("[]*_`<>~\\")
# Emphasis delimiters and '&' (which starts character references such as
# &#8203;) are escaped in catalog text, so names such as ik_llama.cpp render
# literally. scripts/catalog.py forbids backticks and backslashes, so an escape
# can never land inside a code span or double an existing escape.
ESCAPED_PATTERN = re.compile(r"([*_~&])")


class ReadmeError(ValueError):
    """README.md cannot hold the rendered catalog; the message says why."""


def update_readme(text: str, catalog: Catalog) -> str:
    """Return text with the part between the markers replaced by the catalog.

    Raises ValueError when the markers are missing, two headings of the result
    would share an anchor, or an in-page link would point to no heading.
    """
    if text.count(START_MARKER) != 1 or text.count(END_MARKER) != 1:
        raise ReadmeError(f"README.md must contain {START_MARKER} and {END_MARKER} once each")
    before, _, rest = text.partition(START_MARKER)
    _, end, after = rest.partition(END_MARKER)
    if not end:
        raise ReadmeError(f"README.md must contain {START_MARKER} before {END_MARKER}")
    updated = f"{before}{START_MARKER}\n{render_catalog(catalog=catalog)}\n{END_MARKER}{after}"
    headings, links = _outline(markdown=updated)
    marked_up = [heading for heading in headings if INLINE_MARKUP_CHARS & set(heading)]
    if marked_up:
        raise ReadmeError(f"README.md headings must be plain text: {', '.join(marked_up)}")
    anchors = Counter(heading_anchor(text=heading) for heading in headings)
    clashes = sorted(anchor for anchor, count in anchors.items() if count > 1)
    if clashes:
        raise ReadmeError(f"README.md headings share anchors: {', '.join(clashes)}")
    dead = sorted(set(links) - anchors.keys())
    if dead:
        raise ReadmeError(f"README.md links to missing headings: {', '.join(dead)}")
    return updated


def render_catalog(catalog: Catalog) -> str:
    sections = [
        _contents(categories=catalog.categories),
        *(_category_section(category=category, catalog=catalog) for category in catalog.categories),
        _excluded_section(projects=catalog.excluded),
    ]
    return "\n\n".join(sections)


def _contents(categories: tuple[Category, ...]) -> str:
    links = [
        f"- [{category.title}](#{heading_anchor(text=category.title)})" for category in categories
    ]
    excluded_link = f"- [{NOT_INCLUDED_TITLE}](#{heading_anchor(text=NOT_INCLUDED_TITLE)})"
    return "\n".join(["## Spis treści", "", *links, excluded_link])


def _category_section(category: Category, catalog: Catalog) -> str:
    engines = sorted(category.engines, key=lambda engine: engine.name.casefold())
    return "\n".join(
        [
            f"## {category.title}",
            "",
            _escape(text=category.description),
            "",
            "| Silnik | Opis | Licencja |",
            "| --- | --- | --- |",
            *(_engine_row(engine=engine, catalog=catalog) for engine in engines),
        ]
    )


def _engine_row(engine: Engine, catalog: Catalog) -> str:
    notes = [_escape(text=engine.description)]
    successor = catalog.find(repo=engine.superseded_by) if engine.superseded_by else None
    if successor:
        notes.append(f"Następca: {_link(text=successor.name, repo=successor.repo)}.")
    if engine.unavailable:
        notes.append(f"**Repozytorium niedostępne:** {_escape(text=engine.unavailable)}")
    name = _link(text=engine.name, repo=engine.repo)
    return f"| {name} | {' '.join(notes)} | {engine.license} |"


def _excluded_section(projects: tuple[ExcludedProject, ...]) -> str:
    rows = [
        f"| {_project_name(project=project)} | {_escape(text=project.reason)} |"
        for project in sorted(projects, key=lambda project: project.name.casefold())
    ]
    # Polish declines the link text ("kryteriów"), so it is not the title itself.
    intro = (
        "Projekty często nazywane silnikami inference, które nie spełniają "
        f"[kryteriów włączenia](#{heading_anchor(text=CRITERIA_TITLE)})."
    )
    header = ["| Projekt | Powód |", "| --- | --- |"]
    return "\n".join([f"## {NOT_INCLUDED_TITLE}", "", intro, "", *header, *rows])


def _project_name(project: ExcludedProject) -> str:
    if project.repo:
        return _link(text=project.name, repo=project.repo)
    return _escape(text=project.name)


def _link(text: str, repo: str) -> str:
    return f"[{_escape(text=text)}]({GITHUB_URL}/{repo})"


def _escape(text: str) -> str:
    return ESCAPED_PATTERN.sub(repl=r"\\\1", string=text)


def _outline(markdown: str) -> tuple[list[str], list[str]]:
    """ATX heading texts and in-page link targets found outside fenced code."""
    # ponytail: Ignores setext headings, headings inside block quotes, indented
    # code blocks, inline code spans, HTML comments and blocks, and
    # reference-style or HTML links; handle them if the hand-written part of
    # README.md starts using any of them.
    headings: list[str] = []
    links: list[str] = []
    fence = ""
    for line in markdown.replace("\r\n", "\n").split("\n"):
        if fence:
            fence = "" if _closes(line=line, fence=fence) else fence
            continue
        opening = FENCE_PATTERN.match(line)
        if opening:
            fence = opening.group(1)
            continue
        heading = HEADING_PATTERN.fullmatch(line)
        headings += [heading.group(1)] if heading else []
        targets = INTERNAL_LINK_PATTERN.findall(line)
        links += [unquote(string=target) for target in targets if target]
    return headings, links


def _closes(line: str, fence: str) -> bool:
    closing = CLOSING_FENCE_PATTERN.fullmatch(line)
    return bool(closing) and closing.group(1).startswith(fence)
