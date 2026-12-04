"""Behavior of the status policy and of the rendered site page."""

import unittest
from dataclasses import replace
from datetime import UTC, datetime, timedelta

from catalog import Catalog, Category, Engine
from github import RepoFacts
from policy import INACTIVE_AFTER, Status, classify_status
from samples import VLLM
from site_page import render_page

NOW = datetime(2026, 12, 4, tzinfo=UTC)
FACTS = RepoFacts(
    name_with_owner="vllm-project/vllm",
    archived=False,
    fork=False,
    stars=98203,
    created_at=datetime(2023, 2, 9, tzinfo=UTC),
    license="Apache-2.0",
    language="Python",
    last_commit=NOW - timedelta(days=3),
)
TEMPLATE = (
    "{{ENGINE_COUNT}} {{CATEGORY_COUNT}} {{DATA_AS_OF}} {{CATEGORY_OPTIONS}}\n{{ENGINE_ROWS}}"
)


def catalog_of(engine: Engine) -> Catalog:
    servers = Category(id="servers", title="Servers", description="T.", order=1, engines=(engine,))
    return Catalog(categories=(servers,), excluded=())


class ClassifyStatusTest(unittest.TestCase):
    def test_given_github_facts_when_classified_then_the_status_follows_the_policy(self):
        cases = {
            "repository not found": (None, Status.UNAVAILABLE),
            "archived repository": (replace(FACTS, archived=True), Status.ARCHIVED),
            "commit exactly at the limit": (
                replace(FACTS, last_commit=NOW - INACTIVE_AFTER),
                Status.ACTIVE,
            ),
            "no commit for longer than the limit": (
                replace(FACTS, last_commit=NOW - INACTIVE_AFTER - timedelta(days=1)),
                Status.INACTIVE,
            ),
            "no commit data": (replace(FACTS, last_commit=None), Status.INACTIVE),
            "recent commit": (FACTS, Status.ACTIVE),
        }
        for label, (facts, expected) in cases.items():
            with self.subTest(label):
                self.assertEqual(classify_status(facts=facts, now=NOW), expected)


class RenderPageTest(unittest.TestCase):
    def test_given_text_with_html_characters_when_rendered_then_it_is_escaped(self):
        engine = Engine(**{**VLLM, "description": 'Serves "R&D" models.'})

        page = render_page(
            template=TEMPLATE, catalog=catalog_of(engine), facts={engine.repo: FACTS}, now=NOW
        )

        self.assertIn("Serves &quot;R&amp;D&quot; models.", page)

    def test_given_an_engine_with_facts_when_rendered_then_its_row_shows_stars_and_status(self):
        engine = Engine(**VLLM)

        page = render_page(
            template=TEMPLATE, catalog=catalog_of(engine), facts={engine.repo: FACTS}, now=NOW
        )

        self.assertIn('data-status="active"', page)
        self.assertIn("<td>98\u00a0203</td>", page)

    def test_given_a_template_without_a_placeholder_when_rendered_then_it_fails(self):
        with self.assertRaisesRegex(ValueError, "ENGINE_ROWS"):
            render_page(
                template="{{ENGINE_COUNT}} {{CATEGORY_COUNT}} {{DATA_AS_OF}} {{CATEGORY_OPTIONS}}",
                catalog=catalog_of(Engine(**VLLM)),
                facts={},
                now=NOW,
            )


if __name__ == "__main__":
    unittest.main()
