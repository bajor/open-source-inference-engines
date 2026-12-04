"""Editorial policy: which projects are notable enough to list, and what counts
as an active project.

The policy lives apart from the mechanism that fetches GitHub facts
(scripts/github.py), compares them with the catalog (scripts/online.py) and
renders them (scripts/site.py), so a rule can change without touching any of
them. Entries listed regardless of the notability rule explain why in their
`notable_because` field.
"""

from datetime import datetime, timedelta
from enum import Enum

from github import RepoFacts

# A fixed floor keeps the check stable over time: an entry passes or fails
# because its star count changed, never just because days went by.
MIN_STARS = 300
# A repository without a commit on its default branch for this long is shown
# as inactive.
INACTIVE_AFTER = timedelta(days=365)


class Status(Enum):
    ACTIVE = "active"
    INACTIVE = "inactive"
    ARCHIVED = "archived"
    UNAVAILABLE = "unavailable"


def is_notable(stars: int) -> bool:
    """Whether a repository with this many GitHub stars is notable enough to list."""
    return stars >= MIN_STARS


def classify_status(facts: RepoFacts | None, now: datetime) -> Status:
    """The status shown on the site; `facts` is None when GitHub cannot find the repo."""
    if facts is None:
        return Status.UNAVAILABLE
    if facts.archived:
        return Status.ARCHIVED
    if facts.last_commit is None or now - facts.last_commit > INACTIVE_AFTER:
        return Status.INACTIVE
    return Status.ACTIVE
