"""The analysis queue: analyses/README.md lists every catalog engine with a
checkbox. The inference-engine-analysis skill takes the first unchecked one,
writes analyses/<owner>--<name>.md with figures in analyses/<owner>--<name>/,
and checks the engine off.

The file is the source of truth for order and progress, so it can be reordered
by hand. Every command except `check` first syncs it with the catalog (creating
it when missing): catalog engines it lacks are appended to their category, and
unanalyzed engines that left the catalog are dropped. `check`, part of
`make check`, validates the file, the report links and the figures.

Usage:
    python3 scripts/analyses.py next [--repo OWNER/NAME]  # print the engine to analyze
    python3 scripts/analyses.py done OWNER/NAME --head SHA
    python3 scripts/analyses.py skip OWNER/NAME --reason TEXT
    python3 scripts/analyses.py check
"""

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

from catalog import DATA_DIR, ROOT, Catalog, CatalogError, Engine, load_catalog

ANALYSES_DIR = ROOT / "analyses"
QUEUE_NAME = "README.md"
SHORT_SHA_CHARS = 7
HEADER = """# Analizy optymalizacji inference

Kolejka analiz historii commitów silników z katalogu pod kątem optymalizacji
inference. Skill `inference-engine-analysis` bierze pierwszą niezaznaczoną
pozycję, zapisuje raport `<owner>--<repo>.md` z rysunkami w katalogu
`<owner>--<repo>/` i zaznacza pozycję. Kolejność można zmieniać ręcznie; nowe
silniki z katalogu dopisują się na końcu swojej kategorii."""
ITEM_PATTERN = re.compile(r"- \[(?P<mark>[ x])\] (?P<label>.+?) — `(?P<repo>[^`]+)`(?P<rest>.*)")
DONE_PATTERN = re.compile(r" — (?P<day>\d{4}-\d{2}-\d{2}), HEAD `(?P<head>[0-9a-f]{7,40})`")
SKIPPED_PATTERN = re.compile(r" — pominięte (?P<day>\d{4}-\d{2}-\d{2}): (?P<reason>\S.*)")
DONE_LABEL_PATTERN = re.compile(r"\[[^\]]+\]\((?P<target>[^)]+)\)")
HEAD_PATTERN = re.compile(r"[0-9a-f]{7,40}")
IMAGE_PATTERN = re.compile(r"!\[[^\]]*\]\((?P<target>[^)\s]+)\)")
# Figures are served from the site's origin, so they must not run code or load
# anything: no scripts, embedded documents, event handlers or outside links.
UNSAFE_SVG_ELEMENTS = frozenset({"script", "foreignObject", "iframe", "embed", "object"})
# The lookahead holds the optional quote too: outside it, the quote could match
# nothing and let url('#id') through as an outside link.
OUTSIDE_URL_PATTERN = re.compile(r"url\((?!\s*['\"]?#)", re.IGNORECASE)


@dataclass(frozen=True)
class Pending:
    pass


@dataclass(frozen=True)
class Done:
    day: date
    head: str  # the analyzed commit of the engine's default branch

    def __post_init__(self) -> None:
        if not HEAD_PATTERN.fullmatch(self.head):
            raise ValueError(f"head must be 7-40 lowercase hex digits, got {self.head!r}")


@dataclass(frozen=True)
class Skipped:
    day: date
    reason: str

    def __post_init__(self) -> None:
        if not self.reason.strip() or "\n" in self.reason or "`" in self.reason:
            raise ValueError("reason must be one non-empty line without backticks")


Progress = Pending | Done | Skipped


@dataclass(frozen=True)
class Item:
    line: int
    label: str
    repo: str
    progress: Progress


def slug(repo: str) -> str:
    """File name stem for an engine: GitHub owners cannot contain '--'."""
    return repo.lower().replace("/", "--")


def report_name(repo: str) -> str:
    return f"{slug(repo=repo)}.md"


def render_item(engine: Engine, progress: Progress) -> str:
    repo = f"`{engine.repo}`"
    match progress:
        case Pending():
            return f"- [ ] {engine.name} — {repo}"
        case Done(day=day, head=head):
            link = f"[{engine.name}]({report_name(repo=engine.repo)})"
            return f"- [x] {link} — {repo} — {day.isoformat()}, HEAD `{head[:SHORT_SHA_CHARS]}`"
        case Skipped(day=day, reason=reason):
            return f"- [x] {engine.name} — {repo} — pominięte {day.isoformat()}: {reason}"


def parse_items(lines: list[str]) -> tuple[list[Item], list[str]]:
    """The queue items, and a problem for every line that looks like one but is not."""
    items: list[Item] = []
    problems: list[str] = []
    for index, line in enumerate(lines):
        if line.startswith("- ["):
            item = _parse_item(index=index, line=line)
            if isinstance(item, Item):
                items.append(item)
            else:
                problems.append(f"{QUEUE_NAME} line {index + 1}: {item}")
    return items, problems


def _parse_item(index: int, line: str) -> Item | str:
    match = ITEM_PATTERN.fullmatch(line)
    if not match:
        return "expected '- [ ] Name — `owner/name`'"
    progress = _progress(mark=match["mark"], rest=match["rest"])
    if progress is None:
        return "unchecked items end at the repo; checked ones add a date and HEAD or a skip reason"
    return Item(line=index, label=match["label"], repo=match["repo"], progress=progress)


def _progress(mark: str, rest: str) -> Progress | None:
    if mark == " ":
        return Pending() if not rest else None
    if done := DONE_PATTERN.fullmatch(rest):
        return Done(day=date.fromisoformat(done["day"]), head=done["head"])
    if skipped := SKIPPED_PATTERN.fullmatch(rest):
        return Skipped(day=date.fromisoformat(skipped["day"]), reason=skipped["reason"])
    return None


def sync(lines: list[str], catalog: Catalog) -> list[str]:
    """Drop unanalyzed engines that left the catalog, then add the missing ones."""
    items, _ = parse_items(lines=lines)
    dropped = {
        item.line
        for item in items
        if isinstance(item.progress, Pending) and catalog.find(repo=item.repo) is None
    }
    synced = [line for index, line in enumerate(lines) if index not in dropped]
    listed = {item.repo.casefold() for item in items if item.line not in dropped}
    for category in catalog.categories:
        for engine in category.engines_by_name:
            if engine.repo.casefold() not in listed:
                item = render_item(engine=engine, progress=Pending())
                synced = _insert(lines=synced, heading=f"## {category.title}", item=item)
    return synced


def _insert(lines: list[str], heading: str, item: str) -> list[str]:
    """Put item after the last item of the heading's section, adding the section if needed."""
    if heading not in lines:
        return [*lines, "", heading, "", item]
    start = lines.index(heading) + 1
    end = next((i for i in range(start, len(lines)) if lines[i].startswith("## ")), len(lines))
    items = [i for i in range(start, end) if lines[i].startswith("- [")]
    at = items[-1] + 1 if items else start + 1
    return [*lines[:at], item, *lines[at:]]


def next_item(items: list[Item]) -> Item | None:
    return next((item for item in items if isinstance(item.progress, Pending)), None)


def mark(lines: list[str], items: list[Item], engine: Engine, progress: Progress) -> list[str]:
    item = next(item for item in items if item.repo.casefold() == engine.repo.casefold())
    return [
        *lines[: item.line],
        render_item(engine=engine, progress=progress),
        *lines[item.line + 1 :],
    ]


def check(analyses_dir: Path) -> list[str]:
    """Problems with the queue, the reports it links to and the figures."""
    if not analyses_dir.is_dir():
        return []
    reports = sorted(path.name for path in analyses_dir.glob("*.md") if path.name != QUEUE_NAME)
    queue = analyses_dir / QUEUE_NAME
    if not queue.is_file():
        return [f"{name}: report without {QUEUE_NAME}" for name in reports]
    items, problems = parse_items(lines=queue.read_text(encoding="utf-8").splitlines())
    problems += _queue_problems(items=items, analyses_dir=analyses_dir)
    linked = {report_name(repo=item.repo) for item in items if isinstance(item.progress, Done)}
    problems += [f"{name}: not linked from {QUEUE_NAME}" for name in reports if name not in linked]
    for name in reports:
        problems += _image_problems(report=analyses_dir / name, analyses_dir=analyses_dir)
    for path in sorted(analyses_dir.rglob("*.svg")):
        problems += _svg_problems(path=path)
    return problems


def _queue_problems(items: list[Item], analyses_dir: Path) -> list[str]:
    problems: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item.repo.casefold() in seen:
            problems.append(f"{QUEUE_NAME}: {item.repo} is listed twice")
        seen.add(item.repo.casefold())
        if isinstance(item.progress, Done):
            problems += _done_problems(item=item, analyses_dir=analyses_dir)
    return problems


def _done_problems(item: Item, analyses_dir: Path) -> list[str]:
    expected = report_name(repo=item.repo)
    link = DONE_LABEL_PATTERN.fullmatch(item.label)
    if not link or link["target"] != expected:
        return [f"{QUEUE_NAME}: {item.repo} is done but does not link to {expected}"]
    if not (analyses_dir / expected).is_file():
        return [f"{QUEUE_NAME}: {item.repo} links to missing {expected}"]
    return []


def _image_problems(report: Path, analyses_dir: Path) -> list[str]:
    problems: list[str] = []
    for match in IMAGE_PATTERN.finditer(report.read_text(encoding="utf-8")):
        target = match["target"]
        resolved = (analyses_dir / target).resolve()
        inside = resolved.is_relative_to(analyses_dir.resolve())
        if not (target.endswith(".svg") and inside and resolved.is_file()):
            problems.append(f"{report.name}: figure {target} must be an existing SVG in analyses/")
    return problems


def _svg_problems(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        return [f"{path.name}: DOCTYPE and ENTITY declarations are not allowed"]
    try:
        root = ElementTree.fromstring(text)
    except ElementTree.ParseError as error:
        return [f"{path.name}: not well-formed XML ({error})"]
    problems = [f"{path.name}: {problem}" for problem in _svg_root_problems(root=root)]
    problems += [f"{path.name}: {problem}" for problem in _svg_unsafe_parts(root=root)]
    if OUTSIDE_URL_PATTERN.search(text):
        problems.append(f"{path.name}: url() may only point inside the figure (#id)")
    return problems


def _svg_root_problems(root: ElementTree.Element) -> list[str]:
    problems: list[str] = []
    if _local(name=root.tag) != "svg":
        problems.append("root element must be <svg>")
    if "viewBox" not in root.attrib:
        problems.append("<svg> needs a viewBox so it scales")
    if not any(_local(name=child.tag) == "title" for child in root):
        problems.append("<svg> needs a <title> child that names the figure")
    return problems


def _svg_unsafe_parts(root: ElementTree.Element) -> list[str]:
    problems: list[str] = []
    for element in root.iter():
        if _local(name=element.tag) in UNSAFE_SVG_ELEMENTS:
            problems.append(f"<{_local(name=element.tag)}> is not allowed")
        for name, value in element.attrib.items():
            if _local(name=name).lower().startswith("on"):
                problems.append(f"event handler {_local(name=name)} is not allowed")
            if _local(name=name) == "href" and not value.startswith("#"):
                problems.append(f"link {value} leaves the figure")
    return problems


def _local(name: str) -> str:
    """Element or attribute name without its {namespace} prefix."""
    return name.rsplit("}", maxsplit=1)[-1]


def main(
    argv: list[str] | None = None,
    analyses_dir: Path = ANALYSES_DIR,
    data_dir: Path = DATA_DIR,
    today: date | None = None,
) -> int:
    args = _parse_args(argv=argv)
    if args.command == "check":
        return _report(problems=check(analyses_dir=analyses_dir), ok="Analyses OK.")
    try:
        catalog = load_catalog(data_dir=data_dir)
    except CatalogError as error:
        return _report(problems=error.problems, ok="")
    queue = analyses_dir / QUEUE_NAME
    lines = (queue.read_text(encoding="utf-8") if queue.is_file() else HEADER).splitlines()
    _, problems = parse_items(lines=lines)
    if problems:
        return _report(problems=problems, ok="")
    lines = sync(lines=lines, catalog=catalog)
    if args.command == "next":
        return _next(args=args, lines=lines, catalog=catalog, queue=queue)
    day = today or datetime.now(tz=UTC).date()
    return _mark(args=args, lines=lines, catalog=catalog, analyses_dir=analyses_dir, day=day)


def _next(args: argparse.Namespace, lines: list[str], catalog: Catalog, queue: Path) -> int:
    items, _ = parse_items(lines=lines)
    item = next_item(items=items)
    if args.repo:
        item = next((i for i in items if i.repo.casefold() == args.repo.casefold()), None)
        if item is None:
            return _report(problems=[f"{args.repo} is not in the catalog"], ok="")
    _write(queue=queue, lines=lines)
    pending = sum(isinstance(i.progress, Pending) for i in items)
    engine = catalog.find(repo=item.repo) if item else None
    print(json.dumps({"pending": pending, "engine": _describe(engine, catalog)}, indent=2))
    return 0


def _describe(engine: Engine | None, catalog: Catalog) -> dict[str, str] | None:
    if engine is None:
        return None
    category = next(c for c in catalog.categories if engine in c.engines)
    return {
        "name": engine.name,
        "repo": engine.repo,
        "category": category.title,
        "report": f"analyses/{report_name(repo=engine.repo)}",
        "figures": f"analyses/{slug(repo=engine.repo)}/",
    }


def _mark(
    args: argparse.Namespace, lines: list[str], catalog: Catalog, analyses_dir: Path, day: date
) -> int:
    engine = catalog.find(repo=args.repo)
    if engine is None:
        return _report(problems=[f"{args.repo} is not in the catalog"], ok="")
    if args.command == "done" and not (analyses_dir / report_name(repo=engine.repo)).is_file():
        return _report(problems=[f"write analyses/{report_name(repo=engine.repo)} first"], ok="")
    try:
        progress = _progress_from(args=args, day=day)
    except ValueError as error:
        return _report(problems=[str(error)], ok="")
    items, _ = parse_items(lines=lines)
    lines = mark(lines=lines, items=items, engine=engine, progress=progress)
    _write(queue=analyses_dir / QUEUE_NAME, lines=lines)
    print(render_item(engine=engine, progress=progress))
    return 0


def _progress_from(args: argparse.Namespace, day: date) -> Progress:
    if args.command == "done":
        return Done(day=day, head=args.head)
    return Skipped(day=day, reason=args.reason)


def _write(queue: Path, lines: list[str]) -> None:
    queue.parent.mkdir(parents=True, exist_ok=True)
    queue.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _report(problems: list[str], ok: str) -> int:
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    print(ok)
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Manage the analysis queue in analyses/.")
    commands = parser.add_subparsers(dest="command", required=True)
    next_parser = commands.add_parser("next", help="sync the queue and print the next engine")
    next_parser.add_argument("--repo", help="analyze this engine instead of the next one")
    done = commands.add_parser("done", help="check off an analyzed engine")
    done.add_argument("repo")
    done.add_argument("--head", required=True, help="the analyzed commit of the engine")
    skip = commands.add_parser("skip", help="check off an engine that cannot be analyzed")
    skip.add_argument("repo")
    skip.add_argument("--reason", required=True)
    commands.add_parser("check", help="validate the queue, reports and figures")
    return parser.parse_args(argv)


if __name__ == "__main__":
    sys.exit(main())
