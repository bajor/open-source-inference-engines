"""Validate the catalog in data/.

Usage: python3 scripts/build.py
"""

import sys
from pathlib import Path

from catalog import CatalogError, load_catalog

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main(data_dir: Path = DATA_DIR) -> int:
    try:
        catalog = load_catalog(data_dir=data_dir)
    except CatalogError as error:
        return _fail(f"{len(error.problems)} catalog problem(s):", *error.problems)
    print(f"Catalog OK: {len(catalog.engines)} engines in {len(catalog.categories)} categories.")
    return 0


def _fail(summary: str, *details: str) -> int:
    print(summary, *(f"  - {detail}" for detail in details), sep="\n", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
