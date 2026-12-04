"""Optimizations from the engine analyses that fit unpolar, listed on the site's
/unpolar/ page.

analyses/unpolar.toml holds one [[optimization]] per technique that the
inference-engine-analysis skill rated useful for unpolar (the skill's
references/unpolar.md says how). Each entry names a technique heading in its
engine's report and commits that the report cites, so the page cannot link a
section or a commit that the analysis does not contain.
"""

import re
import tomllib
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, cast

from analyses import report_name
from catalog import (
    SENTENCE_FORBIDDEN_CHARS,
    Catalog,
    CatalogError,
    sentence_problems,
    text_problems,
)

DATA_NAME = "unpolar.toml"
TABLE_NAME = "optimization"
FIELDS = frozenset({"engine", "technique", "fit", "reason", "commits"})
# The report heading after "### ", e.g. "T3. Fused prefill GEMM on ARM".
TECHNIQUE_PATTERN = re.compile(r"T\d+\. \S.*")
MAX_TECHNIQUE_CHARS = 100
MAX_REASON_CHARS = 300
FULL_SHA_PATTERN = re.compile(r"[0-9a-f]{40}")


class Fit(Enum):
    HIGH = "high"
    PARTIAL = "partial"


@dataclass(frozen=True)
class Optimization:
    engine: str  # the engine's repo, as in the catalog
    technique: str
    fit: Fit
    reason: str
    commits: tuple[str, ...]

    def __post_init__(self) -> None:
        problems = [
            *text_problems(
                field="technique",
                value=self.technique,
                max_chars=MAX_TECHNIQUE_CHARS,
                forbidden=SENTENCE_FORBIDDEN_CHARS,
            ),
            *sentence_problems(field="reason", value=self.reason, max_chars=MAX_REASON_CHARS),
        ]
        if not TECHNIQUE_PATTERN.fullmatch(self.technique):
            problems.append("technique must be the report heading, 'T<number>. <title>'")
        if not self.commits:
            problems.append("commits must list at least one commit")
        if any(not FULL_SHA_PATTERN.fullmatch(sha) for sha in self.commits):
            problems.append("commits must be full 40-character lowercase SHAs")
        if len(set(self.commits)) != len(self.commits):
            problems.append("commits lists a commit twice")
        if problems:
            raise CatalogError(problems=problems)


def load_optimizations(analyses_dir: Path, catalog: Catalog) -> tuple[Optimization, ...]:
    """Read analyses/unpolar.toml (none yet means no entries) and validate every entry."""
    path = analyses_dir / DATA_NAME
    if not path.is_file():
        return ()
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    problems = [f"unknown top-level key {key!r}" for key in sorted(data.keys() - {TABLE_NAME})]
    found: list[Optimization] = []
    for number, table in enumerate(_tables(data=data), start=1):
        try:
            optimization = _optimization(table=table)
        except CatalogError as error:
            problems += [f"entry {number}: {problem}" for problem in error.problems]
            continue
        found.append(optimization)
        cross = _cross_problems(optimization=optimization, catalog=catalog, root=analyses_dir)
        problems += [f"entry {number}: {problem}" for problem in cross]
    problems += _duplicate_problems(optimizations=found)
    if problems:
        raise CatalogError(problems=[f"{DATA_NAME}: {problem}" for problem in problems])
    return tuple(found)


def _tables(data: dict[str, Any]) -> list[dict[str, Any]]:
    tables = data.get(TABLE_NAME, [])
    if not isinstance(tables, list):
        raise CatalogError(problems=[f"{DATA_NAME}: [[{TABLE_NAME}]] must be an array of tables"])
    return cast(list[dict[str, Any]], tables)


def _optimization(table: dict[str, Any]) -> Optimization:
    unknown = sorted(table.keys() - FIELDS)
    missing = sorted(FIELDS - table.keys())
    if unknown or missing:
        raise CatalogError(problems=[f"unknown keys {unknown}, missing keys {missing}"])
    values = {key: table[key] for key in ("engine", "technique", "reason")}
    if not all(isinstance(value, str) for value in [*values.values(), table["fit"]]):
        raise CatalogError(problems=["engine, technique, fit and reason must be strings"])
    commits = _strings(value=table["commits"])
    if commits is None:
        raise CatalogError(problems=["commits must be a list of strings"])
    if table["fit"] not in {fit.value for fit in Fit}:
        raise CatalogError(problems=[f"fit must be one of {[fit.value for fit in Fit]}"])
    return Optimization(**values, fit=Fit(table["fit"]), commits=commits)


def _strings(value: object) -> tuple[str, ...] | None:
    if not isinstance(value, list):
        return None
    items = cast(list[object], value)
    return tuple(cast(list[str], items)) if all(isinstance(i, str) for i in items) else None


def _cross_problems(optimization: Optimization, catalog: Catalog, root: Path) -> list[str]:
    if catalog.find(repo=optimization.engine) is None:
        return [f"{optimization.engine} is not in the catalog"]
    report = root / report_name(repo=optimization.engine)
    if not report.is_file():
        return [f"{report.name} does not exist"]
    text = report.read_text(encoding="utf-8")
    problems: list[str] = []
    if f"### {optimization.technique}" not in text.splitlines():
        problems.append(f"{report.name} has no heading '### {optimization.technique}'")
    uncited = [sha for sha in optimization.commits if sha not in text]
    problems += [f"{report.name} does not cite commit {sha}" for sha in uncited]
    return problems


def _duplicate_problems(optimizations: list[Optimization]) -> list[str]:
    seen: set[tuple[str, str]] = set()
    problems: list[str] = []
    for optimization in optimizations:
        key = (optimization.engine.casefold(), optimization.technique)
        if key in seen:
            problems.append(f"{optimization.engine} {optimization.technique} is listed twice")
        seen.add(key)
    return problems
