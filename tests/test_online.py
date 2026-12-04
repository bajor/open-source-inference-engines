"""Behavior of the GitHub client and of the online comparison with the catalog."""

import unittest
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from catalog import Catalog, Category, Engine
from github import GitHubError, RepoFacts, TransientError, fetch_repos, with_retries
from online import online_problems
from policy import MIN_STARS, is_notable

VLLM = Engine(
    name="vLLM",
    repo="vllm-project/vllm",
    license="Apache-2.0",
    description="High-throughput LLM serving engine.",
)
VLLM_FACTS = RepoFacts(
    name_with_owner="vllm-project/vllm",
    archived=False,
    fork=False,
    stars=98203,
    created_at=datetime(2023, 2, 9, tzinfo=UTC),
    license="Apache-2.0",
    language="Python",
    last_commit=datetime(2026, 12, 4, tzinfo=UTC),
)
VLLM_NODE = {
    "nameWithOwner": "vllm-project/vllm",
    "isArchived": False,
    "isFork": False,
    "stargazerCount": 98203,
    "createdAt": "2023-02-09T00:00:00Z",
    "licenseInfo": {"spdxId": "Apache-2.0"},
    "primaryLanguage": {"name": "Python"},
    "defaultBranchRef": {"target": {"committedDate": "2026-12-04T00:00:00Z"}},
}


def catalog_of(engine: Engine) -> Catalog:
    servers = Category(id="servers", title="Servers", description="T.", order=1, engines=(engine,))
    return Catalog(categories=(servers,), excluded=())


def notable(stars: int) -> bool:
    return True


def not_notable(stars: int) -> bool:
    return False


def problems_for(engine: Engine, facts: RepoFacts | None) -> list[str]:
    return online_problems(
        catalog=catalog_of(engine), facts={engine.repo: facts}, is_notable=notable
    )


class FetchReposTest(unittest.TestCase):
    def test_given_repos_when_fetched_then_each_owner_and_name_is_sent_as_variables(self):
        sent: list[dict[str, str]] = []

        def post(query: str, variables: dict[str, str]) -> dict[str, Any]:
            sent.append(variables)
            return {"data": {"r0": VLLM_NODE, "r1": VLLM_NODE}}

        fetch_repos(repos=["vllm-project/vllm", "acme/gone"], post=post)

        self.assertEqual(sent, [{"o0": "vllm-project", "n0": "vllm", "o1": "acme", "n1": "gone"}])

    def test_given_a_found_and_a_missing_repo_when_fetched_then_facts_and_none_come_back(self):
        def post(query: str, variables: dict[str, str]) -> dict[str, Any]:
            return {"data": {"r0": VLLM_NODE, "r1": None}, "errors": [{"type": "NOT_FOUND"}]}

        facts = fetch_repos(repos=["vllm-project/vllm", "acme/gone"], post=post)

        self.assertEqual(facts, {"vllm-project/vllm": VLLM_FACTS, "acme/gone": None})

    def test_given_another_graphql_error_when_fetched_then_it_raises(self):
        def post(query: str, variables: dict[str, str]) -> dict[str, Any]:
            return {"errors": [{"type": "RATE_LIMITED"}]}

        with self.assertRaises(GitHubError):
            fetch_repos(repos=["vllm-project/vllm"], post=post)


class WithRetriesTest(unittest.TestCase):
    def test_given_two_transient_failures_when_called_then_the_third_attempt_wins(self):
        outcomes: list[object] = [TransientError("503"), TransientError("timeout"), {"data": {}}]

        def call() -> dict[str, Any]:
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return {"data": {}}

        self.assertEqual(with_retries(call=call, sleep=lambda seconds: None), {"data": {}})

    def test_given_only_transient_failures_when_called_then_the_last_error_propagates(self):
        def call() -> dict[str, Any]:
            raise TransientError("503")

        with self.assertRaises(TransientError):
            with_retries(call=call, sleep=lambda seconds: None)


class OnlineProblemsTest(unittest.TestCase):
    def test_given_matching_facts_when_compared_then_nothing_is_reported(self):
        self.assertEqual(problems_for(engine=VLLM, facts=VLLM_FACTS), [])

    def test_given_github_disagrees_when_compared_then_the_mismatch_is_reported(self):
        unavailable = replace(VLLM, unavailable="Gone private.")
        cases = {
            "repository not found": (VLLM, None, "not found on GitHub"),
            "repository moved": (
                VLLM,
                replace(VLLM_FACTS, name_with_owner="vllm/vllm"),
                "vllm/vllm",
            ),
            "license changed": (VLLM, replace(VLLM_FACTS, license="GPL-3.0"), "reports GPL-3.0"),
            "unavailable repository is back": (unavailable, VLLM_FACTS, "reachable again"),
        }
        for label, (engine, facts, expected) in cases.items():
            with self.subTest(label):
                problems = problems_for(engine=engine, facts=facts)
                self.assertTrue(any(expected in problem for problem in problems), problems)

    def test_given_a_repo_the_policy_rejects_when_compared_then_it_is_reported(self):
        problems = online_problems(
            catalog=catalog_of(VLLM), facts={VLLM.repo: VLLM_FACTS}, is_notable=not_notable
        )

        self.assertTrue(any("below the policy" in problem for problem in problems), problems)

    def test_given_an_explained_entry_the_policy_rejects_when_compared_then_it_passes(self):
        explained = replace(VLLM, notable_because="Requested by the catalog owner.")

        problems = online_problems(
            catalog=catalog_of(explained), facts={VLLM.repo: VLLM_FACTS}, is_notable=not_notable
        )

        self.assertEqual(problems, [])


class NotabilityPolicyTest(unittest.TestCase):
    def test_given_star_counts_around_the_floor_when_judged_then_only_the_floor_and_above_pass(
        self,
    ):
        self.assertEqual(
            [is_notable(stars=MIN_STARS - 1), is_notable(stars=MIN_STARS)], [False, True]
        )
