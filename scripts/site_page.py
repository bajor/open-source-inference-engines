"""Render the GitHub Pages site: the catalog page and the unpolar page.

The table is rendered into index.html at build time, so the page works without
JavaScript. Every catalog and GitHub value is HTML-escaped: unlike README.md,
nothing sanitizes this page.
"""

import shutil
from datetime import datetime
from html import escape
from pathlib import Path

from analyses import report_name
from catalog import Catalog, Category, Engine, heading_anchor
from github import RepoFacts
from policy import Status, classify_status
from unpolar import Fit, Optimization

TEMPLATE_DIR = Path(__file__).resolve().parent.parent / "site"
TEMPLATE_NAME = "index.html"
UNPOLAR_TEMPLATE_NAME = "unpolar.html"
UNPOLAR_DIR = "unpolar"
REPORTS_URL = "https://github.com/bajor/open-source-inference-engines/blob/main/analyses"
SHORT_SHA_CHARS = 7
FIT_LABELS = {Fit.HIGH: "wysokie", Fit.PARTIAL: "częściowe"}
NO_OPTIMIZATIONS = (
    '<p class="summary">Brak wpisów: pojawią się, gdy skill '
    "inference-engine-analysis przeanalizuje pierwsze silniki.</p>"
)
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
    catalog: Catalog,
    facts: dict[str, RepoFacts | None],
    now: datetime,
    out_dir: Path,
    optimizations: tuple[Optimization, ...],
) -> None:
    """Write index.html, unpolar/index.html and the static assets into out_dir."""
    (out_dir / UNPOLAR_DIR).mkdir(parents=True, exist_ok=True)
    template = (TEMPLATE_DIR / TEMPLATE_NAME).read_text(encoding="utf-8")
    page = render_page(template=template, catalog=catalog, facts=facts, now=now)
    (out_dir / TEMPLATE_NAME).write_text(page, encoding="utf-8")
    unpolar_template = (TEMPLATE_DIR / UNPOLAR_TEMPLATE_NAME).read_text(encoding="utf-8")
    unpolar_page = render_unpolar_page(
        template=unpolar_template, catalog=catalog, optimizations=optimizations
    )
    (out_dir / UNPOLAR_DIR / TEMPLATE_NAME).write_text(unpolar_page, encoding="utf-8")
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
            for engine in category.engines_by_name
        ),
    }
    return _fill(template=template, name=TEMPLATE_NAME, values=values)


def render_unpolar_page(
    template: str, catalog: Catalog, optimizations: tuple[Optimization, ...]
) -> str:
    """The unpolar page: high fits first, then by engine and technique."""
    ordered = sorted(
        optimizations, key=lambda o: (o.fit != Fit.HIGH, o.engine.casefold(), o.technique)
    )
    rows = [_optimization_row(optimization=o, catalog=catalog) for o in ordered]
    values = {
        "{{OPTIMIZATION_COUNT}}": str(len(optimizations)),
        "{{OPTIMIZATIONS}}": _optimization_table(rows=rows) if rows else NO_OPTIMIZATIONS,
    }
    return _fill(template=template, name=UNPOLAR_TEMPLATE_NAME, values=values)


def _optimization_table(rows: list[str]) -> str:
    headers = ["Technika", "Silnik", "Dopasowanie", "Dlaczego pasuje", "Commity"]
    head = "".join(f'<th scope="col">{header}</th>' for header in headers)
    return "\n".join(
        [
            '<div class="table-wrap"><table>',
            '<caption class="visually-hidden">Optymalizacje pasujące do unpolar</caption>',
            f"<thead><tr>{head}</tr></thead>",
            "<tbody>",
            *rows,
            "</tbody></table></div>",
        ]
    )


def _optimization_row(optimization: Optimization, catalog: Catalog) -> str:
    engine = catalog.find(repo=optimization.engine)
    name = engine.name if engine else optimization.engine
    report = f"{REPORTS_URL}/{report_name(repo=optimization.engine)}"
    section = f"{report}#{heading_anchor(text=optimization.technique)}"
    commits = " ".join(
        _link(text=sha[:SHORT_SHA_CHARS], url=f"{GITHUB_URL}/{optimization.engine}/commit/{sha}")
        for sha in optimization.commits
    )
    fit = optimization.fit
    cells = [
        _link(text=optimization.technique, url=section),
        _link(text=name, url=f"{GITHUB_URL}/{optimization.engine}"),
        f'<span class="status fit-{fit.value}">{FIT_LABELS[fit]}</span>',
        escape(optimization.reason),
        commits,
    ]
    return "<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>"


def _fill(template: str, name: str, values: dict[str, str]) -> str:
    """Fill {{PLACEHOLDERS}}; each must appear exactly once."""
    for placeholder, value in values.items():
        if template.count(placeholder) != 1:
            raise ValueError(f"{name} must contain {placeholder} exactly once")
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
