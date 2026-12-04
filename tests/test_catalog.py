"""Behavior of the catalog parser and of its records."""

import contextlib
import io
import json
import tempfile
import unittest
from collections.abc import Mapping
from pathlib import Path

import build
from catalog import Catalog, CatalogError, Category, Engine, InvalidRecord, parse_catalog

VLLM = {
    "name": "vLLM",
    "repo": "vllm-project/vllm",
    "license": "Apache-2.0",
    "description": "High-throughput LLM serving engine.",
}
LLAMA_CPP = {
    "name": "llama.cpp",
    "repo": "ggml-org/llama.cpp",
    "license": "MIT",
    "description": "LLM inference in C/C++.",
}


def toml_table(header: str, values: Mapping[str, object]) -> str:
    # JSON strings, integers and booleans are valid TOML values.
    pairs = (f"{key} = {json.dumps(value, ensure_ascii=False)}" for key, value in values.items())
    return "\n".join([header, *pairs])


EXCLUDED_VLLM = {"name": "vLLM", "repo": "vllm-project/vllm", "reason": "Test reason."}

# (category id, order, engines)
CategorySpec = tuple[str, int, list[dict[str, str]]]


def parse(categories: list[CategorySpec], excluded: list[dict[str, str]] | None = None) -> Catalog:
    files = {
        category_id: "\n".join(
            [
                toml_table(
                    header="", values={"title": category_id, "description": "T.", "order": order}
                ),
                *(toml_table(header="[[engine]]", values=engine) for engine in engines),
            ]
        )
        for category_id, order, engines in categories
    }
    projects = "\n".join(toml_table(header="[[project]]", values=item) for item in excluded or [])
    return parse_catalog(category_files=files, excluded_file=projects or "project = []")


SERVERS: list[CategorySpec] = [("servers", 1, [VLLM])]
BROKEN_RULE_CASES: dict[str, tuple[list[CategorySpec], list[dict[str, str]], str]] = {
    "license outside the OSI allowlist": (
        [("servers", 1, [{**VLLM, "license": "BUSL-1.1"}])],
        [],
        "BUSL-1.1",
    ),
    "license with a line break": (
        [("servers", 1, [{**VLLM, "license": "MIT\nOR Apache-2.0"}])],
        [],
        "license contains",
    ),
    "license with unbalanced parentheses": (
        [("servers", 1, [{**VLLM, "license": "(MIT"}])],
        [],
        "missing ')'",
    ),
    "license with a dangling operator": (
        [("servers", 1, [{**VLLM, "license": "(MIT OR) Apache-2.0"}])],
        [],
        "expected a license id",
    ),
    "repo given as a URL": (
        [("servers", 1, [{**VLLM, "repo": "https://github.com/vllm-project/vllm"}])],
        [],
        "must be 'owner/name'",
    ),
    "repo owner that cannot exist on GitHub": (
        [("servers", 1, [{**VLLM, "repo": "-acme/tool"}])],
        [],
        "must be 'owner/name'",
    ),
    "zero-width space in a name": (
        [("servers", 1, [{**VLLM, "name": "vLLM\u200b"}])],
        [],
        "U+200B",
    ),
    "repo name made of dots": (
        [("servers", 1, [{**VLLM, "repo": "vllm-project/.."}])],
        [],
        "must be 'owner/name'",
    ),
    "misspelled key": (
        [("servers", 1, [{**VLLM, "licence": "MIT"}])],
        [],
        "unknown key 'licence'",
    ),
    "HTML inside a description": (
        [("servers", 1, [{**VLLM, "description": "Ends <!-- catalog:end --> here."}])],
        [],
        "'<'",
    ),
    "backslash that would escape a Markdown link or cell": (
        [("servers", 1, [{**VLLM, "name": "vLLM\\"}])],
        [],
        "'\\\\'",
    ),
    "backtick that would change how Markdown renders the text": (
        [("servers", 1, [{**VLLM, "description": "Uses `ik_llama` kernels."}])],
        [],
        "'`'",
    ),
    "description without words": (
        [("servers", 1, [{**VLLM, "description": ". ."}])],
        [],
        "has no words",
    ),
    "exception after a license it does not apply to": (
        [("servers", 1, [{**VLLM, "license": "MIT WITH LLVM-exception"}])],
        [],
        "not allowed after MIT",
    ),
    "run of spaces in a name": (
        [("servers", 1, [{**VLLM, "name": "vLLM  Serve"}])],
        [],
        "run of spaces",
    ),
    "invisible combining mark in a name": (
        [("servers", 1, [{**VLLM, "name": "vLLM\u034f"}])],
        [],
        "U+034F",
    ),
    "repo with a .git suffix": (
        [("servers", 1, [{**VLLM, "repo": "vllm-project/vllm.git"}])],
        [],
        "must not end in '.git'",
    ),
    "pipe that would break a Markdown table": (
        [("servers", 1, [{**VLLM, "description": "Fast | cheap."}])],
        [],
        "'|'",
    ),
    "bracket that would break the README link": (
        [("servers", 1, [{**VLLM, "name": "vLLM]"}])],
        [],
        "']'",
    ),
    "same repo twice with different case": (
        [("servers", 1, [VLLM, {**LLAMA_CPP, "repo": "VLLM-Project/vllm"}])],
        [],
        "duplicate repo",
    ),
    "successor that is not listed": (
        [("servers", 1, [{**VLLM, "superseded_by": "acme/missing"}])],
        [],
        "not in the catalog",
    ),
    "successor that is itself superseded": (
        [
            (
                "servers",
                1,
                [
                    {**VLLM, "superseded_by": "ggml-org/llama.cpp"},
                    {**LLAMA_CPP, "superseded_by": "vllm-project/vllm"},
                ],
            )
        ],
        [],
        "points to a superseded engine",
    ),
    "engine superseded by itself": (
        [("servers", 1, [{**VLLM, "superseded_by": "vllm-project/vllm"}])],
        [],
        "points to the engine itself",
    ),
    "category without engines": ([("servers", 1, [])], [], "missing 'engine'"),
    "two engines with the same name": (
        [("servers", 1, [VLLM, {**LLAMA_CPP, "name": "vLLM"}])],
        [],
        "duplicate engine name",
    ),
    "two categories with the same order": (
        [*SERVERS, ("local", 1, [LLAMA_CPP])],
        [],
        "share order 1",
    ),
    "excluded repo that is also listed": (
        SERVERS,
        [EXCLUDED_VLLM],
        "repo both listed and excluded",
    ),
    "excluded name that is also listed": (
        SERVERS,
        [{"name": "VLLM", "reason": "Test reason."}],
        "name both listed and excluded: vLLM, VLLM",
    ),
}


class ParseCatalogTest(unittest.TestCase):
    def test_given_two_categories_when_parsed_then_they_follow_their_order_field(self):
        catalog = parse(categories=[("servers", 2, [VLLM]), ("local", 1, [LLAMA_CPP])])

        self.assertEqual([category.id for category in catalog.categories], ["local", "servers"])

    def test_given_a_broken_rule_when_parsed_then_the_problem_is_reported(self):
        for label, (categories, excluded, expected) in BROKEN_RULE_CASES.items():
            with self.subTest(label):
                self.assert_reported(categories=categories, excluded=excluded, expected=expected)

    def test_given_compound_spdx_licenses_when_an_engine_is_built_then_they_are_accepted(self):
        for expression in [
            "Apache-2.0 OR MIT",
            "Apache-2.0 WITH LLVM-exception",
            "(Apache-2.0 OR MIT) AND BSD-3-Clause",
        ]:
            with self.subTest(expression):
                self.assertEqual(Engine(**{**VLLM, "license": expression}).license, expression)

    def test_given_markdown_unsafe_category_text_when_built_then_it_is_rejected(self):
        cases = {
            "title ending with '#'": {"title": "Servers #"},
            "title with a leading space": {"title": " Servers"},
            "description starting with a heading marker": {"description": "# Heading."},
            "description opening an HTML block": {"description": "Hidden <details> block."},
            "description starting like a list": {"description": "12. Engines."},
        }
        for label, override in cases.items():
            texts = {"title": "Servers", "description": "Test.", **override}
            with self.subTest(label), self.assertRaises(InvalidRecord):
                Category(id="servers", order=1, engines=(Engine(**VLLM),), **texts)

    def test_given_a_bad_category_title_and_a_bad_engine_when_parsed_then_both_are_reported(self):
        header = toml_table(header="", values={"title": "# bad", "description": "T.", "order": 1})
        engine = toml_table(header="[[engine]]", values={**VLLM, "license": "BUSL-1.1"})

        with self.assertRaises(CatalogError) as raised:
            parse_catalog(category_files={"servers": f"{header}\n{engine}"}, excluded_file="")

        problems = "\n".join(raised.exception.problems)
        self.assertIn("title must be plain", problems)
        self.assertIn("BUSL-1.1", problems)

    def test_given_categories_that_clash_or_misorder_when_built_then_it_is_rejected(self):
        engines = (Engine(**VLLM),)
        cases = {
            "same title in another case": (
                ("GPU servers", 1),
                ("GPU Servers", 2),
                "title anchor",
            ),
            "titles with the same anchor": (("GPU servers", 1), ("GPU (servers)", 2), "anchor"),
            "categories out of order": (("Local", 2), ("Servers", 1), "sorted"),
        }
        for label, (
            (first_title, first_order),
            (second_title, second_order),
            expected,
        ) in cases.items():
            first = Category(
                id="a", title=first_title, description="T.", order=first_order, engines=engines
            )
            second = Category(
                id="b", title=second_title, description="T.", order=second_order, engines=engines
            )
            with self.subTest(label), self.assertRaisesRegex(InvalidRecord, expected):
                Catalog(categories=(first, second), excluded=())

    def assert_reported(
        self, categories: list[CategorySpec], excluded: list[dict[str, str]], expected: str
    ) -> None:
        with self.assertRaises(CatalogError) as raised:
            parse(categories=categories, excluded=excluded)
        problems = raised.exception.problems
        self.assertTrue(any(expected in problem for problem in problems), problems)


class ValidateCommandTest(unittest.TestCase):
    def test_given_a_category_file_without_toml_suffix_when_validated_then_it_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "engines").mkdir()
            servers = toml_table(header="", values={"title": "S", "description": "T.", "order": 1})
            engine = toml_table(header="[[engine]]", values=VLLM)
            (root / "engines" / "servers.toml").write_text(f"{servers}\n{engine}\n")
            (root / "engines" / "speech.TOML").write_text("")
            (root / "excluded.toml").write_text("")
            errors = io.StringIO()

            with contextlib.redirect_stderr(errors):
                status = build.main(data_dir=root)

            self.assertEqual(status, 1)
            self.assertIn("speech.TOML: category files must end in .toml", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
