"""Validate the catalog in data/, regenerate README.md and build the site.

Usage:
    python3 scripts/build.py                     # validate and rewrite README.md
    python3 scripts/build.py --check             # validate; fail if README.md is stale
    python3 scripts/build.py --check --online    # also check every repo on GitHub
    python3 scripts/build.py --check --site DIR  # also build the site into DIR
"""

import argparse
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from analyses import ANALYSES_DIR
from catalog import DATA_DIR, ROOT, Catalog, CatalogError, load_catalog
from github import GitHubError, fetch_repos, graphql_post
from online import online_problems
from policy import is_notable
from readme import ReadmeError, update_readme
from site_page import write_site
from unpolar import Optimization, load_optimizations

README_PATH = ROOT / "README.md"
STALE_README = "README.md is out of date: run `make readme` and commit the result."
TOKEN_VARIABLE = "GITHUB_TOKEN"


class BuildFailure(Exception):
    """A build step failed; `summary` and `details` say why."""

    def __init__(self, summary: str, details: list[str] | None = None) -> None:
        super().__init__(summary)
        self.summary = summary
        self.details = details or []


def main(
    argv: list[str] | None = None,
    data_dir: Path = DATA_DIR,
    readme_path: Path = README_PATH,
    analyses_dir: Path = ANALYSES_DIR,
) -> int:
    args = _parse_args(argv=argv)
    try:
        catalog = load_catalog(data_dir=data_dir)
        optimizations = load_optimizations(analyses_dir=analyses_dir, catalog=catalog)
        _update_readme(catalog=catalog, readme_path=readme_path, check=args.check)
        if args.online or args.site:
            _github_step(
                catalog=catalog, check=args.online, site=args.site, optimizations=optimizations
            )
    except CatalogError as error:
        return _fail(f"{len(error.problems)} catalog problem(s):", *error.problems)
    except UnicodeDecodeError as error:
        return _fail(summary=f"{readme_path}: not UTF-8 ({error.reason})")
    except BuildFailure as error:
        return _fail(error.summary, *error.details)
    except (OSError, ReadmeError, GitHubError) as error:
        return _fail(summary=str(error))
    print(f"Catalog OK: {len(catalog.engines)} engines in {len(catalog.categories)} categories.")
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate the catalog and build its outputs.")
    parser.add_argument(
        "--check", action="store_true", help="fail instead of rewriting a stale README.md"
    )
    parser.add_argument(
        "--online", action="store_true", help=f"check every repository on GitHub ({TOKEN_VARIABLE})"
    )
    parser.add_argument(
        "--site", type=Path, help=f"build the site into this directory ({TOKEN_VARIABLE})"
    )
    return parser.parse_args(argv)


def _update_readme(catalog: Catalog, readme_path: Path, check: bool) -> None:
    current = readme_path.read_text(encoding="utf-8", newline="")
    updated = update_readme(text=current, catalog=catalog)
    if updated == current:
        return
    if check:
        raise BuildFailure(summary=STALE_README)
    readme_path.write_text(data=updated, encoding="utf-8", newline="")
    print(f"{readme_path.name} updated.")


def _github_step(
    catalog: Catalog, check: bool, site: Path | None, optimizations: tuple[Optimization, ...]
) -> None:
    token = os.environ.get(TOKEN_VARIABLE)
    if not token:
        raise BuildFailure(summary=f"set {TOKEN_VARIABLE}, e.g. {TOKEN_VARIABLE}=$(gh auth token)")
    repos = [engine.repo for engine in catalog.engines]
    facts = fetch_repos(repos=repos, post=graphql_post(token=token))
    problems = online_problems(catalog=catalog, facts=facts, is_notable=is_notable)
    if check and problems:
        raise BuildFailure(summary=f"{len(problems)} online problem(s):", details=problems)
    if site:
        now = datetime.now(tz=UTC)
        write_site(catalog=catalog, facts=facts, now=now, out_dir=site, optimizations=optimizations)
        print(f"Site written to {site}.")


def _fail(summary: str, *details: str) -> int:
    print(summary, *(f"  - {detail}" for detail in details), sep="\n", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
