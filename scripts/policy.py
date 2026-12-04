"""Editorial policy: which projects are notable enough to list in the catalog.

The policy lives apart from the mechanism that fetches GitHub facts
(scripts/github.py) and compares them with the catalog (scripts/online.py), so
the rule can change without touching either. Entries listed regardless of this
rule explain why in their `notable_because` field.
"""

# A fixed floor keeps the check stable over time: an entry passes or fails
# because its star count changed, never just because days went by.
MIN_STARS = 300


def is_notable(stars: int) -> bool:
    """Whether a repository with this many GitHub stars is notable enough to list."""
    return stars >= MIN_STARS
