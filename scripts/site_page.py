"""Render the GitHub Pages site: one static page that lists the whole catalog.

The table is rendered into index.html at build time, so the page works without
JavaScript. Every catalog and GitHub value is HTML-escaped: unlike README.md,
nothing sanitizes this page.
"""

import shutil
from datetime import datetime
from html import escape
from pathlib import Path

from catalog import Catalog, Category, Engine
from github import RepoFacts
from policy import Status, classify_status

TEMPLATE_DIR = Path(__file__).resolve().parent.parent / "site"
TEMPLATE_NAME = "index.html"
STATIC_FILES = ("style.css", "app.js")
GITHUB_URL = "https://github.com"
MISSING = "—"
# Polish groups thousands with a space; a comma would read as a decimal point.
THOUSANDS_SEPARATOR = "\u00a0"  # no-break space, so a number never wraps
STATUS_LABELS = {
    Status.ACTIVE: "Aktywny",
    Status.INACTIVE: "Nieaktywny",
    Status.ARCHIVED: "Zarchiwizowany",
    Status.UNAVAILABLE: "Niedostępny",
}


def write_site(
    catalog: Catalog, facts: dict[str, RepoFacts | None], now: datetime, out_dir: Path
) -> None:
    """Write index.html and the static assets into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    template = (TEMPLATE_DIR / TEMPLATE_NAME).read_text(encoding="utf-8")
    page = render_page(template=template, catalog=catalog, facts=facts, now=now)
    (out_dir / TEMPLATE_NAME).write_text(page, encoding="utf-8")
    for name in STATIC_FILES:
        shutil.copyfile(TEMPLATE_DIR / name, out_dir / name)


def render_page(
    template: str, catalog: Catalog, facts: dict[str, RepoFacts | None], now: datetime
) -> str:
    """Fill the template's {{PLACEHOLDERS}}; each must appear exactly once."""
    values = {
        "{{ENGINE_COUNT}}": str(len(catalog.engines)),
        "{{CATEGORY_COUNT}}": str(len(catalog.categories)),
        "{{DATA_AS_OF}}": f"{now:%Y-%m-%d %H:%M} UTC",
        "{{CATEGORY_OPTIONS}}": "\n".join(
            f'<option value="{escape(c.id)}">{escape(c.title)}</option>' for c in catalog.categories
        ),
        "{{ENGINE_ROWS}}": "\n".join(
            _row(
                engine=engine,
                category=category,
                catalog=catalog,
                fact=facts.get(engine.repo),
                now=now,
            )
            for category in catalog.categories
            for engine in sorted(category.engines, key=lambda engine: engine.name.casefold())
        ),
    }
    for placeholder, value in values.items():
        if template.count(placeholder) != 1:
            raise ValueError(f"{TEMPLATE_NAME} must contain {placeholder} exactly once")
        template = template.replace(placeholder, value)
    return template


def _row(
    engine: Engine, category: Category, catalog: Catalog, fact: RepoFacts | None, now: datetime
) -> str:
    status = classify_status(facts=fact, now=now)
    stars = fact.stars if fact else None
    updated = f"{fact.last_commit:%Y-%m-%d}" if fact and fact.last_commit else ""
    attributes = {
        "data-name": engine.name.casefold(),
        "data-category": category.id,
        "data-category-order": str(category.order),
        "data-status": status.value,
        "data-stars": "" if stars is None else str(stars),
        "data-updated": updated,
    }
    cells = [
        _link(text=engine.name, url=f"{GITHUB_URL}/{engine.repo}"),
        escape(category.title),
        _description(engine=engine, catalog=catalog),
        escape(engine.license),
        escape(fact.language or MISSING) if fact else MISSING,
        MISSING if stars is None else f"{stars:,}".replace(",", THOUSANDS_SEPARATOR),
        f'<time datetime="{updated}">{updated}</time>' if updated else MISSING,
        f'<span class="status status-{status.value}">{STATUS_LABELS[status]}</span>',
    ]
    attribute_text = " ".join(f'{key}="{escape(value)}"' for key, value in attributes.items())
    return f"<tr {attribute_text}>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>"


def _description(engine: Engine, catalog: Catalog) -> str:
    parts = [escape(engine.description)]
    successor = catalog.find(repo=engine.superseded_by) if engine.superseded_by else None
    if successor:
        link = _link(text=successor.name, url=f"{GITHUB_URL}/{successor.repo}")
        parts.append(f'<span class="note">Następca: {link}.</span>')
    if engine.unavailable:
        parts.append(
            f'<span class="note">Repozytorium niedostępne: {escape(engine.unavailable)}</span>'
        )
    return " ".join(parts)


def _link(text: str, url: str) -> str:
    return f'<a href="{escape(url)}">{escape(text)}</a>'
