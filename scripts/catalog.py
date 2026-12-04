"""Load and validate the curated catalog stored in data/.

The TOML files in data/ are the single source of truth for every listed and
excluded project. An invalid catalog cannot be built: records check their
domain rules on construction, and field types are checked by the parser (for
data) and by pyright (for code).

Unreadable files are reported before anything is parsed; then the parser
reports the problems of every file at once. A record that lacks a required
field is reported for that alone, since its other rules need the whole record.
Catalog-wide rules (duplicates, references, order) run once every record is
valid.
"""

import re
import tomllib
import unicodedata
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from operator import attrgetter
from pathlib import Path
from typing import Any, cast

ENGINES_DIR = "engines"  # data/<ENGINES_DIR>/<category id>.toml
EXCLUDED_FILE = "excluded.toml"  # data/<EXCLUDED_FILE>
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MAX_NAME_CHARS = 40
MAX_SENTENCE_CHARS = 200
# Long enough for "(Apache-2.0 OR MIT) AND BSD-3-Clause"; also bounds parser recursion.
MAX_LICENSE_CHARS = 80
# GitHub owner/name. Owners are alphanumeric with single inner hyphens; a
# name made only of dots ("." or "..") is not a repository.
REPO_PATTERN = re.compile(r"[A-Za-z0-9](?:-?[A-Za-z0-9])*/(?!\.+$)[A-Za-z0-9._-]+")
MAX_OWNER_CHARS = 39  # GitHub's limit for user and organization names
MAX_REPO_NAME_CHARS = 100  # GitHub's limit for repository names
GIT_SUFFIX = ".git"  # GitHub does not allow it at the end of a repository name
CATEGORY_ID_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
# Unicode categories of invisible or ambiguous characters: controls (incl. line
# breaks), format characters (zero-width, bidi overrides), line and paragraph
# separators, private-use and unassigned code points. Spaces other than U+0020
# (category Zs) are rejected separately.
INVISIBLE_CATEGORIES = frozenset({"Cc", "Cf", "Zl", "Zp", "Co", "Cn"})
# Default_Ignorable_Code_Point ranges outside those categories (Unicode
# DerivedCoreProperties) plus U+2800 BRAILLE PATTERN BLANK: characters that
# render as nothing, so names that differ only by them look identical.
INVISIBLE_RANGES = (
    (0x034F, 0x034F),
    (0x115F, 0x1160),
    (0x17B4, 0x17B5),
    (0x180B, 0x180F),
    (0x2800, 0x2800),
    (0x3164, 0x3164),
    (0xFE00, 0xFE0F),
    (0xFFA0, 0xFFA0),
    (0xE0000, 0xE0FFF),
)
SPACE_SEPARATOR_CATEGORY = "Zs"
ORDINARY_SPACE = " "
# Characters that break Markdown structure: the table cell separator, angle
# brackets (raw HTML, including comments that hide content), and backticks and
# backslashes, which change how the text around them renders or escapes.
# Emphasis markers (*, _, ~) stay allowed; scripts/readme.py escapes them.
# Brackets would start Markdown links, and names are themselves link text.
SENTENCE_FORBIDDEN_CHARS = frozenset("|<>`\\[]")
NAME_FORBIDDEN_CHARS = SENTENCE_FORBIDDEN_CHARS
# Category titles become Markdown headings and anchors, so they stay plain text
# without emphasis or heading markers: Latin letters, accented ones included
# (Polish titles need ą or ł, which GitHub keeps in anchors), digits and a few
# punctuation marks. Other scripts stay out, so no title can imitate another
# with look-alike letters.
LATIN_LETTERS = "A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u017f"  # without × and ÷
CATEGORY_TITLE_PATTERN = re.compile(rf"[{LATIN_LETTERS}0-9][{LATIN_LETTERS}0-9 /&,'().+-]*")
# Unicode categories GitHub keeps in heading anchors besides letters and
# marks (\p{Word}): decimal and letter numbers, connector punctuation.
ANCHOR_CATEGORIES = frozenset({"Nd", "Nl", "Pc"})
# A category description is a Markdown paragraph: it must start like prose,
# not like a list item ("1." or "1)").
DESCRIPTION_START_PATTERN = re.compile(r"(?!\d+[.)](?:\s|$))[^\W_]")

# ponytail: An accepted subset of OSI-approved licenses, not the full OSI list;
# add an id when an OSI-approved project needs it.
# OSI-approved licenses accepted in the catalog. Ids use the spelling of
# GitHub's license API (generic GPL-family ids such as GPL-3.0); the project's
# LICENSE file decides which license applies, also where GitHub reports
# NOASSERTION.
OSI_LICENSES = frozenset(
    {
        "0BSD",
        "AGPL-3.0",
        "Apache-2.0",
        "Artistic-2.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "BSL-1.0",
        "EPL-2.0",
        "EUPL-1.2",
        "GPL-2.0",
        "GPL-3.0",
        "ISC",
        "LGPL-2.1",
        "LGPL-3.0",
        "MIT",
        "MIT-0",
        "MPL-2.0",
        "NCSA",
        "UPL-1.0",
        "Unlicense",
        "Zlib",
    }
)
# SPDX exception id -> licenses it may follow in "<license> WITH <exception>".
LICENSE_EXCEPTIONS: dict[str, frozenset[str]] = {"LLVM-exception": frozenset({"Apache-2.0"})}
SPDX_TOKEN = re.compile(r"\(|\)|[^\s()]+")
SPDX_KEYWORDS = frozenset({"AND", "OR", "WITH"})

Table = dict[str, Any]  # a parsed TOML table
# Key -> (type, required). Unknown keys are rejected to catch typos.
Schema = dict[str, tuple[type, bool]]
CATEGORY_SCHEMA: Schema = {
    "title": (str, True),
    "description": (str, True),
    "order": (int, True),
    "engine": (list, True),
}
ENGINE_SCHEMA: Schema = {
    "name": (str, True),
    "repo": (str, True),
    "license": (str, True),
    "description": (str, True),
    "superseded_by": (str, False),
    "unavailable": (str, False),
    "notable_because": (str, False),
}
EXCLUDED_FILE_SCHEMA: Schema = {"project": (list, False)}
EXCLUDED_SCHEMA: Schema = {"name": (str, True), "reason": (str, True), "repo": (str, False)}


class InvalidRecord(ValueError):
    """A record that breaks a catalog rule; carries every broken rule."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems


class CatalogError(Exception):
    """The catalog on disk is invalid; `problems` lists every reason."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("\n".join(problems))
        self.problems = problems


@dataclass(frozen=True)
class Engine:
    name: str
    repo: str
    license: str
    description: str
    superseded_by: str | None = None
    unavailable: str | None = None
    notable_because: str | None = None

    def __post_init__(self) -> None:
        problems = [
            *_name_problems(field="name", value=self.name),
            *_repo_problems(field="repo", value=self.repo),
            *_license_problems(expression=self.license),
            *sentence_problems(field="description", value=self.description),
        ]
        if self.superseded_by is not None:
            problems += _repo_problems(field="superseded_by", value=self.superseded_by)
        if self.superseded_by is not None and _same(left=self.superseded_by, right=self.repo):
            problems.append("superseded_by points to the engine itself")
        if self.unavailable is not None:
            problems += sentence_problems(field="unavailable", value=self.unavailable)
        if self.notable_because is not None:
            problems += sentence_problems(field="notable_because", value=self.notable_because)
        _raise_if(problems=problems)


@dataclass(frozen=True)
class Category:
    id: str
    title: str
    description: str
    order: int
    engines: tuple[Engine, ...]

    def __post_init__(self) -> None:
        problems = _category_field_problems(
            category_id=self.id, title=self.title, description=self.description
        )
        if not self.engines:
            problems.append("category has no [[engine]] entries")
        _raise_if(problems=problems)

    @property
    def engines_by_name(self) -> tuple[Engine, ...]:
        """The engines in display order: by name, ignoring case."""
        return tuple(sorted(self.engines, key=lambda engine: engine.name.casefold()))


@dataclass(frozen=True)
class ExcludedProject:
    name: str
    reason: str
    repo: str | None = None

    def __post_init__(self) -> None:
        problems = [
            *_name_problems(field="name", value=self.name),
            *sentence_problems(field="reason", value=self.reason),
        ]
        if self.repo is not None:
            problems += _repo_problems(field="repo", value=self.repo)
        _raise_if(problems=problems)


@dataclass(frozen=True)
class Catalog:
    categories: tuple[Category, ...]
    excluded: tuple[ExcludedProject, ...]

    def __post_init__(self) -> None:
        listed_repos = [engine.repo for engine in self.engines]
        excluded_repos = [project.repo for project in self.excluded if project.repo]
        listed_names = [engine.name for engine in self.engines]
        excluded_names = [project.name for project in self.excluded]
        _raise_if(
            problems=[
                *_shared_orders(categories=self.categories),
                *_order_problems(categories=self.categories),
                *(["catalog has no categories"] if not self.categories else []),
                *_duplicates(label="category id", values=[c.id for c in self.categories]),
                *_duplicates(
                    label="category title anchor",
                    values=[heading_anchor(text=c.title) for c in self.categories],
                ),
                *_duplicates(label="repo", values=listed_repos),
                *_duplicates(label="engine name", values=listed_names),
                *_duplicates(label="excluded repo", values=excluded_repos),
                *_duplicates(label="excluded project name", values=excluded_names),
                *_overlaps(
                    label="repo both listed and excluded", left=listed_repos, right=excluded_repos
                ),
                *_overlaps(
                    label="name both listed and excluded", left=listed_names, right=excluded_names
                ),
                *_successor_problems(engines=self.engines),
            ]
        )

    @property
    def engines(self) -> tuple[Engine, ...]:
        return tuple(engine for category in self.categories for engine in category.engines)

    def find(self, repo: str) -> Engine | None:
        """The listed engine with this repo, compared as the duplicate checks do."""
        key = _comparable(name=repo)
        return next((e for e in self.engines if _comparable(name=e.repo) == key), None)


def load_catalog(data_dir: Path) -> Catalog:
    """Read data_dir/engines/*.toml and data_dir/excluded.toml, then parse them.

    Raises CatalogError listing the problems found.
    """
    engines_dir = data_dir / ENGINES_DIR
    try:
        listing = sorted(engines_dir.iterdir())
    except OSError as error:
        raise CatalogError(problems=[f"{ENGINES_DIR}: cannot list ({error.strerror})"]) from None
    # Hidden files are editor or OS artifacts, except a hidden category file,
    # which would silently drop its engines.
    paths = [path for path in listing if not path.name.startswith(".")]
    problems = [
        f"{ENGINES_DIR}/{path.name}: hidden category file"
        for path in listing
        if path.name.startswith(".") and path.name.lower().endswith(".toml")
    ]
    problems += [
        f"{ENGINES_DIR}/{path.name}: category files must end in .toml"
        for path in paths
        if path.suffix != ".toml"
    ]
    texts = {
        path.stem: _read(path=path, label=f"{ENGINES_DIR}/{path.name}", problems=problems)
        for path in paths
        if path.suffix == ".toml"
    }
    excluded_file = _read(path=data_dir / EXCLUDED_FILE, label=EXCLUDED_FILE, problems=problems)
    if problems:
        raise CatalogError(problems=problems)
    category_files = {category_id: text for category_id, text in texts.items() if text is not None}
    return parse_catalog(category_files=category_files, excluded_file=excluded_file or "")


def _read(path: Path, label: str, problems: list[str]) -> str | None:
    try:
        return path.read_text(encoding="utf-8-sig")  # tolerates a byte-order mark
    except UnicodeDecodeError as error:
        problems.append(f"{label}: not UTF-8 ({error.reason})")
    except OSError as error:
        problems.append(f"{label}: cannot read ({error.strerror})")
    return None


def parse_catalog(category_files: dict[str, str], excluded_file: str) -> Catalog:
    """Build the catalog from TOML texts keyed by category id, plus excluded.toml.

    Raises CatalogError listing every problem found.
    """
    problems: list[str] = []
    categories = [
        _category(category_id=category_id, text=text, problems=problems)
        for category_id, text in category_files.items()
    ]
    excluded = _excluded(text=excluded_file, problems=problems)
    if problems:
        raise CatalogError(problems=problems)
    ordered = sorted((c for c in categories if c is not None), key=attrgetter("order"))
    values: Table = {"categories": tuple(ordered), "excluded": excluded}
    catalog = _construct(where="catalog", factory=Catalog, values=values, problems=problems)
    if catalog is None:
        raise CatalogError(problems=problems)
    return catalog


def _category(category_id: str, text: str, problems: list[str]) -> Category | None:
    where = f"{ENGINES_DIR}/{category_id}.toml"
    table = _parse_toml(text=text, where=where, problems=problems)
    if table is None:
        return None
    values = _fields(where=where, table=table, schema=CATEGORY_SCHEMA, problems=problems)
    complete = _complete(values=values, schema=CATEGORY_SCHEMA)
    items: list[object] = values.pop("engine") or []
    engines = [
        _record(
            where=f"{where}: engine #{number}",
            factory=Engine,
            schema=ENGINE_SCHEMA,
            item=item,
            problems=problems,
        )
        for number, item in enumerate(items, start=1)
    ]
    if complete and None in engines:
        field_problems = _category_field_problems(
            category_id=category_id, title=values["title"], description=values["description"]
        )
        problems.extend(f"{where}: {problem}" for problem in field_problems)
    if not complete or None in engines:
        return None
    values |= {"id": category_id, "engines": tuple(e for e in engines if e is not None)}
    return _construct(where=where, factory=Category, values=values, problems=problems)


def _excluded(text: str, problems: list[str]) -> tuple[ExcludedProject, ...]:
    where = EXCLUDED_FILE
    table = _parse_toml(text=text, where=where, problems=problems)
    if table is None:
        return ()
    values = _fields(where=where, table=table, schema=EXCLUDED_FILE_SCHEMA, problems=problems)
    items: list[object] = values["project"] or []
    projects = [
        _record(
            where=f"{where}: project #{number}",
            factory=ExcludedProject,
            schema=EXCLUDED_SCHEMA,
            item=item,
            problems=problems,
        )
        for number, item in enumerate(items, start=1)
    ]
    return tuple(project for project in projects if project is not None)


def _record[T](
    where: str, factory: Callable[..., T], schema: Schema, item: object, problems: list[str]
) -> T | None:
    if not isinstance(item, dict):
        problems.append(f"{where}: must be a table")
        return None
    table = cast(Table, item)
    name = table.get("name")
    label = f"{where} ({name!r})" if isinstance(name, str) else where
    values = _fields(where=label, table=table, schema=schema, problems=problems)
    if not _complete(values=values, schema=schema):
        return None
    return _construct(where=label, factory=factory, values=values, problems=problems)


def _construct[T](
    where: str, factory: Callable[..., T], values: Table, problems: list[str]
) -> T | None:
    try:
        return factory(**values)
    except InvalidRecord as error:
        problems.extend(f"{where}: {problem}" for problem in error.problems)
        return None


def _parse_toml(text: str, where: str, problems: list[str]) -> Table | None:
    try:
        return tomllib.loads(text)
    except (tomllib.TOMLDecodeError, RecursionError) as error:
        problems.append(f"{where}: invalid TOML: {error}")
        return None


def _fields(where: str, table: Table, schema: Schema, problems: list[str]) -> Table:
    unknown = sorted(table.keys() - schema.keys())
    problems.extend(f"{where}: unknown key {key!r}" for key in unknown)
    return {
        key: _field(where=where, value=table.get(key), key=key, spec=spec, problems=problems)
        for key, spec in schema.items()
    }


def _field(
    where: str, value: object, key: str, spec: tuple[type, bool], problems: list[str]
) -> Any:
    kind, required = spec
    if value is None and required:
        problems.append(f"{where}: missing {key!r}")
    if value is not None and type(value) is not kind:  # rejects bool where int is expected
        problems.append(f"{where}: {key!r} must be {kind.__name__}")
        return None
    return value


def _complete(values: Table, schema: Schema) -> bool:
    return all(values[key] is not None for key, (_, required) in schema.items() if required)


def _raise_if(problems: list[str]) -> None:
    if problems:
        raise InvalidRecord(problems=problems)


def _category_field_problems(category_id: str, title: str, description: str) -> list[str]:
    problems = [
        *_name_problems(field="title", value=title),
        *sentence_problems(field="description", value=description),
    ]
    if not CATEGORY_TITLE_PATTERN.fullmatch(title):
        problems.append("title must be Latin letters, digits and /&,'().+- only")
    if not DESCRIPTION_START_PATTERN.match(description):
        problems.append("description must start with a letter or digit, not Markdown syntax")
    if not CATEGORY_ID_PATTERN.fullmatch(category_id):
        problems.append(f"category id {category_id!r} must be lowercase words joined by '-'")
    return problems


def _name_problems(field: str, value: str) -> list[str]:
    return text_problems(
        field=field, value=value, max_chars=MAX_NAME_CHARS, forbidden=NAME_FORBIDDEN_CHARS
    )


def sentence_problems(field: str, value: str, max_chars: int = MAX_SENTENCE_CHARS) -> list[str]:
    """Rules for prose rendered into Markdown and HTML: also used outside the catalog."""
    problems = text_problems(
        field=field, value=value, max_chars=max_chars, forbidden=SENTENCE_FORBIDDEN_CHARS
    )
    if not value.endswith("."):
        problems.append(f"{field} must end with a period")
    return problems


def text_problems(field: str, value: str, max_chars: int, forbidden: frozenset[str]) -> list[str]:
    problems: list[str] = []
    if not value.strip():
        problems.append(f"{field} is empty")
    elif value != value.strip():
        problems.append(f"{field} has leading or trailing whitespace")
    if "  " in value:
        problems.append(f"{field} has a run of spaces")
    if value.strip() and not any(char.isalnum() for char in value):
        problems.append(f"{field} has no words")
    if len(value) > max_chars:
        problems.append(f"{field} is longer than {max_chars} characters")
    found = sorted(forbidden & set(value))
    if found:
        problems.append(f"{field} contains {', '.join(repr(char) for char in found)}")
    invisible = sorted({f"U+{ord(char):04X}" for char in value if _is_invisible(char=char)})
    if invisible:
        problems.append(f"{field} contains invisible characters {', '.join(invisible)}")
    return problems


def _is_invisible(char: str) -> bool:
    category = unicodedata.category(char)
    is_odd_space = category == SPACE_SEPARATOR_CATEGORY and char != ORDINARY_SPACE
    in_ranges = any(start <= ord(char) <= end for start, end in INVISIBLE_RANGES)
    return category in INVISIBLE_CATEGORIES or is_odd_space or in_ranges


def _comparable(name: str) -> str:
    """Form for duplicate checks: compatibility-normalized and case-folded."""
    return unicodedata.normalize("NFKC", name).casefold()


def _repo_problems(field: str, value: str) -> list[str]:
    owner, _, name = value.partition("/")
    too_long = len(owner) > MAX_OWNER_CHARS or len(name) > MAX_REPO_NAME_CHARS
    if not REPO_PATTERN.fullmatch(value) or too_long:
        return [f"{field} must be 'owner/name', got {value!r}"]
    if name.lower().endswith(GIT_SUFFIX):
        return [f"{field} must not end in {GIT_SUFFIX!r}"]
    return []


# A license id and the exception that follows it with WITH, if any.
LicenseTerm = tuple[str, str | None]
ParseResult = tuple[list[LicenseTerm], int]  # terms found, position after them


def _license_problems(expression: str) -> list[str]:
    basic_problems = text_problems(
        field="license",
        value=expression,
        max_chars=MAX_LICENSE_CHARS,
        forbidden=SENTENCE_FORBIDDEN_CHARS,
    )
    if basic_problems:
        return basic_problems
    try:
        terms = _spdx_terms(expression=expression)
    except ValueError as error:
        return [f"license {expression!r} is not an SPDX expression: {error}"]
    problems = [
        f"license {expression!r}: {license_id} is not in OSI_LICENSES; use GitHub's spelling "
        "(e.g. GPL-3.0, not GPL-3.0-or-later), or add the id if OSI approves the license"
        for license_id, _ in terms
        if license_id not in OSI_LICENSES
    ]
    problems += [
        f"license {expression!r}: {exception} is not allowed after {license_id}"
        for license_id, exception in terms
        if exception and license_id not in LICENSE_EXCEPTIONS.get(exception, frozenset())
    ]
    return problems


def license_ids(expression: str) -> frozenset[str]:
    """License ids in a valid SPDX expression, without exceptions."""
    return frozenset(license_id for license_id, _ in _spdx_terms(expression=expression))


def _spdx_terms(expression: str) -> list[LicenseTerm]:
    """Terms of an SPDX expression: or := and (OR and)*; and := primary (AND primary)*;
    primary := '(' or ')' | id [WITH id]. Raises ValueError when malformed."""
    tokens = SPDX_TOKEN.findall(expression)
    terms, position = _spdx_sequence(tokens=tokens, start=0, operator="OR")
    if position != len(tokens):
        raise ValueError(f"unexpected {tokens[position]!r}")
    return terms


def _spdx_sequence(tokens: list[str], start: int, operator: str) -> ParseResult:
    """Operands joined by operator; OR binds operands that are AND sequences."""
    terms, position = _spdx_operand(tokens=tokens, start=start, operator=operator)
    while _peek(tokens=tokens, position=position) == operator:
        more, position = _spdx_operand(tokens=tokens, start=position + 1, operator=operator)
        terms += more
    return terms, position


def _spdx_operand(tokens: list[str], start: int, operator: str) -> ParseResult:
    if operator == "OR":
        return _spdx_sequence(tokens=tokens, start=start, operator="AND")
    return _spdx_primary(tokens=tokens, start=start)


def _spdx_primary(tokens: list[str], start: int) -> ParseResult:
    token = _peek(tokens=tokens, position=start)
    if token == "(":
        terms, position = _spdx_sequence(tokens=tokens, start=start + 1, operator="OR")
        if _peek(tokens=tokens, position=position) != ")":
            raise ValueError("missing ')'")
        return terms, position + 1
    if not token or token == ")" or token in SPDX_KEYWORDS:
        raise ValueError(f"expected a license id, got {token or 'the end'!r}")
    if _peek(tokens=tokens, position=start + 1) != "WITH":
        return [(token, None)], start + 1
    exception = _peek(tokens=tokens, position=start + 2)
    if not exception or exception in SPDX_KEYWORDS or exception in "()":
        raise ValueError(f"expected an exception id after WITH, got {exception or 'the end'!r}")
    return [(token, exception)], start + 3


def _peek(tokens: list[str], position: int) -> str:
    return tokens[position] if position < len(tokens) else ""


def heading_anchor(text: str) -> str:
    """GitHub's anchor for a plain-text heading: lowercase; keep letters, marks,
    decimal and letter numbers, connector punctuation such as '_', spaces and
    '-'; spaces become hyphens."""
    kept = "".join(char for char in text.lower() if _kept_in_anchor(char=char))
    return kept.replace(" ", "-")


def _kept_in_anchor(char: str) -> bool:
    category = unicodedata.category(char)
    return category[0] in "LM" or category in ANCHOR_CATEGORIES or char in " -"


def _order_problems(categories: tuple[Category, ...]) -> list[str]:
    orders = [category.order for category in categories]
    return [] if orders == sorted(orders) else ["categories must be sorted by their order field"]


def _shared_orders(categories: tuple[Category, ...]) -> list[str]:
    ids_by_order: dict[int, list[str]] = {}
    for category in categories:
        ids_by_order.setdefault(category.order, []).append(category.id)
    return [
        f"categories {', '.join(ids)} share order {order}"
        for order, ids in sorted(ids_by_order.items())
        if len(ids) > 1
    ]


def _duplicates(label: str, values: Iterable[str]) -> list[str]:
    spellings = _spellings(values=values)
    return [
        f"duplicate {label}: {', '.join(names)}" for names in spellings.values() if len(names) > 1
    ]


def _overlaps(label: str, left: Iterable[str], right: Iterable[str]) -> list[str]:
    left_spellings, right_spellings = _spellings(values=left), _spellings(values=right)
    shared = sorted(left_spellings.keys() & right_spellings.keys())
    return [f"{label}: {', '.join(left_spellings[key] + right_spellings[key])}" for key in shared]


def _spellings(values: Iterable[str]) -> dict[str, list[str]]:
    """Original spellings grouped by their comparable form."""
    groups: dict[str, list[str]] = {}
    for value in values:
        groups.setdefault(_comparable(name=value), []).append(value)
    return groups


def _successor_problems(engines: tuple[Engine, ...]) -> list[str]:
    listed = {_comparable(name=engine.repo) for engine in engines}
    superseded = {_comparable(name=engine.repo) for engine in engines if engine.superseded_by}
    problems: list[str] = []
    for engine in engines:
        target = _comparable(name=engine.superseded_by or "")
        if target and target not in listed:
            problems.append(
                f"{engine.name}: superseded_by {engine.superseded_by} is not in the catalog"
            )
        if target in superseded:
            problems.append(f"{engine.name}: superseded_by points to a superseded engine")
    return problems


def _same(left: str, right: str) -> bool:
    return _comparable(name=left) == _comparable(name=right)
