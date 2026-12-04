"""Fetch repository facts from the GitHub GraphQL API in batches.

The network boundary is the `Post` callable: `graphql_post(token)` returns the
real one; tests pass a function that returns a saved response.
"""

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any, cast

GRAPHQL_URL = "https://api.github.com/graphql"
USER_AGENT = "open-source-inference-engines-catalog"
BATCH_SIZE = 50  # repositories per query, far below GitHub's node limit
MAX_ATTEMPTS = 3
RETRY_DELAY_S = 10  # the first retry waits this long, the second twice as long
REQUEST_TIMEOUT_S = 30
RETRYABLE_HTTP_STATUS = frozenset({429, 500, 502, 503, 504})
NOT_FOUND_ERROR = "NOT_FOUND"
NO_LICENSE_ASSERTION = "NOASSERTION"
REPOSITORY_FIELDS = (
    "nameWithOwner isArchived isFork stargazerCount createdAt "
    "licenseInfo { spdxId } primaryLanguage { name } "
    "defaultBranchRef { target { ... on Commit { committedDate } } }"
)

JsonObject = dict[str, Any]
# (query, variables) -> decoded GraphQL response
Post = Callable[[str, dict[str, str]], JsonObject]


@dataclass(frozen=True)
class RepoFacts:
    name_with_owner: str
    archived: bool
    fork: bool
    stars: int
    created_at: datetime
    license: str | None  # SPDX id; None when GitHub cannot tell
    language: str | None
    last_commit: datetime | None  # newest commit on the default branch


class GitHubError(Exception):
    """GitHub did not answer usefully; the message says why."""


class TransientError(GitHubError):
    """A failure worth retrying: timeouts, rate limits and 5xx responses."""


def fetch_repos(repos: list[str], post: Post) -> dict[str, RepoFacts | None]:
    """Facts per owner/name; None marks a repository GitHub cannot find."""
    facts: dict[str, RepoFacts | None] = {}
    for start in range(0, len(repos), BATCH_SIZE):
        facts |= _fetch_batch(repos=repos[start : start + BATCH_SIZE], post=post)
    return facts


def graphql_post(token: str, sleep: Callable[[float], None] = time.sleep) -> Post:
    """The real Post: an authenticated HTTPS request with retries."""

    def post(query: str, variables: dict[str, str]) -> JsonObject:
        request = urllib.request.Request(
            GRAPHQL_URL,
            data=json.dumps({"query": query, "variables": variables}).encode(),
            headers={
                "Authorization": f"bearer {token}",
                "Content-Type": "application/json",
                "User-Agent": USER_AGENT,
            },
        )
        return with_retries(call=lambda: _send(request=request), sleep=sleep)

    return post


def with_retries(call: Callable[[], JsonObject], sleep: Callable[[float], None]) -> JsonObject:
    """Run call; retry transient failures with a growing delay. The last failure propagates."""
    for attempt in range(1, MAX_ATTEMPTS):
        try:
            return call()
        except TransientError:
            sleep(RETRY_DELAY_S * attempt)
    return call()


def _fetch_batch(repos: list[str], post: Post) -> dict[str, RepoFacts | None]:
    query, variables = _batch_query(repos=repos)
    response = post(query, variables)
    errors: list[JsonObject] = response.get("errors") or []
    unexpected = [error for error in errors if error.get("type") != NOT_FOUND_ERROR]
    if unexpected:
        raise GitHubError(f"GraphQL errors: {unexpected}")
    data: JsonObject = response.get("data") or {}
    return {repo: _facts(node=data.get(f"r{index}")) for index, repo in enumerate(repos)}


def _batch_query(repos: list[str]) -> tuple[str, dict[str, str]]:
    params: list[str] = []
    fields: list[str] = []
    variables: dict[str, str] = {}
    for index, repo in enumerate(repos):
        owner, name = repo.split("/")
        params.append(f"$o{index}: String!, $n{index}: String!")
        fields.append(
            f"r{index}: repository(owner: $o{index}, name: $n{index}) {{ {REPOSITORY_FIELDS} }}"
        )
        variables |= {f"o{index}": owner, f"n{index}": name}
    return f"query({', '.join(params)}) {{ {' '.join(fields)} }}", variables


def _facts(node: JsonObject | None) -> RepoFacts | None:
    if node is None:
        return None
    head: str | None = _child(node=_child(node=node, key="defaultBranchRef"), key="target").get(
        "committedDate"
    )
    spdx: str | None = _child(node=node, key="licenseInfo").get("spdxId")
    language: str | None = _child(node=node, key="primaryLanguage").get("name")
    return RepoFacts(
        name_with_owner=node["nameWithOwner"],
        archived=node["isArchived"],
        fork=node["isFork"],
        stars=node["stargazerCount"],
        created_at=datetime.fromisoformat(node["createdAt"]),
        license=None if spdx in (None, NO_LICENSE_ASSERTION) else spdx,
        language=language,
        last_commit=datetime.fromisoformat(head) if head else None,
    )


def _child(node: JsonObject, key: str) -> JsonObject:
    """A nested JSON object, or an empty one when GitHub returned null."""
    value = node.get(key)
    return cast(JsonObject, value) if isinstance(value, dict) else {}


def _send(request: urllib.request.Request) -> JsonObject:
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
            result: JsonObject = json.load(response)
            return result
    except urllib.error.HTTPError as error:
        if error.code in RETRYABLE_HTTP_STATUS:
            raise TransientError(f"HTTP {error.code} from GitHub") from error
        raise GitHubError(f"HTTP {error.code} from GitHub: {error.reason}") from error
    except (urllib.error.URLError, TimeoutError) as error:
        raise TransientError(f"cannot reach GitHub: {error}") from error
