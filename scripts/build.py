"""Validate the catalog in data/ and regenerate the catalog section of README.md.

Usage:
    python3 scripts/build.py           # validate and rewrite README.md
    python3 scripts/build.py --check   # validate and fail if README.md is stale
    python3 scripts/build.py --check --online   # also check every repo on GitHub
"""

import argparse
import os
import sys
from pathlib import Path

from catalog import Catalog, CatalogError, load_catalog
from github import GitHubError, fetch_repos, graphql_post
from online import online_problems
from policy import is_notable
from readme import ReadmeError, update_readme

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
README_PATH = ROOT / "README.md"
STALE_README = "README.md is out of date: run `make readme` and commit the result."
TOKEN_VARIABLE = "GITHUB_TOKEN"


def main(
    argv: list[str] | None = None, data_dir: Path = DATA_DIR, readme_path: Path = README_PATH
) -> int:
    parser = argparse.ArgumentParser(description="Validate the catalog and regenerate README.md.")
    parser.add_argument(
        "--check", action="store_true", help="fail instead of rewriting a stale README.md"
    )
    parser.add_argument(
        "--online",
        action="store_true",
        help=f"also check every repository on GitHub ({TOKEN_VARIABLE})",
    )
    args = parser.parse_args(argv)
    try:
        catalog = load_catalog(data_dir=data_dir)
        current = readme_path.read_text(encoding="utf-8", newline="")
        updated = update_readme(text=current, catalog=catalog)
        if args.check and updated != current:
            return _fail(summary=STALE_README)
        if updated != current:
            readme_path.write_text(data=updated, encoding="utf-8", newline="")
            print(f"{readme_path.name} updated.")
    except CatalogError as error:
        return _fail(f"{len(error.problems)} catalog problem(s):", *error.problems)
    except UnicodeDecodeError as error:
        return _fail(summary=f"{readme_path}: not UTF-8 ({error.reason})")
    except (OSError, ReadmeError) as error:
        return _fail(summary=str(error))
    if args.online:
        try:
            problems = _online_problems(catalog=catalog)
        except GitHubError as error:
            return _fail(summary=f"GitHub check failed: {error}")
        if problems:
            return _fail(f"{len(problems)} online problem(s):", *problems)
    print(f"Catalog OK: {len(catalog.engines)} engines in {len(catalog.categories)} categories.")
    return 0


def _online_problems(catalog: Catalog) -> list[str]:
    token = os.environ.get(TOKEN_VARIABLE)
    if not token:
        return [f"set {TOKEN_VARIABLE}, for example {TOKEN_VARIABLE}=$(gh auth token)"]
    repos = [engine.repo for engine in catalog.engines]
    facts = fetch_repos(repos=repos, post=graphql_post(token=token))
    return online_problems(catalog=catalog, facts=facts, is_notable=is_notable)


def _fail(summary: str, *details: str) -> int:
    print(summary, *(f"  - {detail}" for detail in details), sep="\n", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
