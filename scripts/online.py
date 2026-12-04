"""Compare every listed engine with what GitHub reports about its repository."""

from typing import Protocol

from catalog import Catalog, Engine, license_ids
from github import RepoFacts


class NotabilityPolicy(Protocol):
    def __call__(self, stars: int) -> bool: ...


def online_problems(
    catalog: Catalog, facts: dict[str, RepoFacts | None], is_notable: NotabilityPolicy
) -> list[str]:
    """Problems found by comparing each listed engine with its GitHub facts."""
    return [
        problem
        for engine in catalog.engines
        for problem in _engine_problems(
            engine=engine, fact=facts.get(engine.repo), is_notable=is_notable
        )
    ]


def _engine_problems(
    engine: Engine, fact: RepoFacts | None, is_notable: NotabilityPolicy
) -> list[str]:
    if engine.unavailable:
        if fact is None:
            return []
        return [f"{engine.name}: {engine.repo} is reachable again; remove `unavailable`"]
    if fact is None:
        return [f"{engine.name}: {engine.repo} not found on GitHub (deleted, private or moved)"]
    problems: list[str] = []
    if fact.name_with_owner != engine.repo:
        problems.append(f"{engine.name}: GitHub names it {fact.name_with_owner}; update `repo`")
    if fact.license is not None and fact.license not in license_ids(expression=engine.license):
        problems.append(
            f"{engine.name}: GitHub reports {fact.license}, catalog says {engine.license}"
        )
    if engine.notable_because is None and not is_notable(stars=fact.stars):
        problems.append(
            f"{engine.name}: {fact.stars} stars is below the policy in scripts/policy.py; "
            "remove it or explain it in `notable_because`"
        )
    return problems
