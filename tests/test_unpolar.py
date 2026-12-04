"""Behavior of analyses/unpolar.toml validation and of the /unpolar/ page."""

import tempfile
import unittest
from collections.abc import Mapping
from pathlib import Path

from catalog import Catalog, CatalogError, Category, Engine
from samples import LLAMA_CPP, VLLM, toml_table
from site_page import NO_OPTIMIZATIONS, render_unpolar_page
from unpolar import load_optimizations

SHA = "0123456789abcdef0123456789abcdef01234567"
OTHER_SHA = "fedcba9876543210fedcba9876543210fedcba98"
TECHNIQUE = "T2. Fused prefill GEMM"
REPORT = f"# llama.cpp\n\n### {TECHNIQUE}\n\n[`0123456`](https://github.com/ggml-org/llama.cpp/commit/{SHA})\n"
ENTRY = {
    "engine": "ggml-org/llama.cpp",
    "technique": TECHNIQUE,
    "fit": "high",
    "reason": "Skraca prefill przy batchu 1 na CPU & Accelerate.",
    "commits": [SHA],
}
TEMPLATE = "<p>{{OPTIMIZATION_COUNT}}</p>\n{{OPTIMIZATIONS}}"


def catalog() -> Catalog:
    servers = Category(
        id="local",
        title="Lokalne",
        description="T.",
        order=1,
        engines=(Engine(**VLLM), Engine(**LLAMA_CPP)),
    )
    return Catalog(categories=(servers,), excluded=())


class UnpolarTestCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.analyses = Path(tmp.name)
        (self.analyses / "ggml-org--llama.cpp.md").write_text(REPORT, encoding="utf-8")

    def write_entries(self, *entries: Mapping[str, object]) -> None:
        tables = [toml_table(header="[[optimization]]", values=entry) for entry in entries]
        (self.analyses / "unpolar.toml").write_text("\n".join(tables) + "\n", encoding="utf-8")


class LoadOptimizationsTest(UnpolarTestCase):
    def test_given_no_data_file_when_loaded_then_there_are_no_optimizations(self):
        self.assertEqual(load_optimizations(analyses_dir=self.analyses, catalog=catalog()), ())

    def test_given_an_entry_backed_by_its_report_when_loaded_then_it_is_returned(self):
        self.write_entries(ENTRY)

        (optimization,) = load_optimizations(analyses_dir=self.analyses, catalog=catalog())

        self.assertEqual((optimization.technique, optimization.commits), (TECHNIQUE, (SHA,)))

    def test_given_an_entry_the_analyses_do_not_back_when_loaded_then_it_is_rejected(self):
        cases = {
            "engine outside the catalog": ({"engine": "acme/other"}, "not in the catalog"),
            "engine without a report": ({"engine": "vllm-project/vllm"}, "does not exist"),
            "technique missing from the report": (
                {"technique": "T9. Something else"},
                "has no heading '### T9. Something else'",
            ),
            "commit the report does not cite": (
                {"commits": [SHA, OTHER_SHA]},
                f"does not cite commit {OTHER_SHA}",
            ),
            "short commit": ({"commits": ["0123456"]}, "full 40-character"),
            "technique without its number": ({"technique": "Fused prefill GEMM"}, "T<number>"),
            "unknown fit": ({"fit": "maybe"}, "fit must be one of"),
            "unknown key": ({"notes": "x"}, "unknown keys ['notes']"),
            "markup in the reason": ({"reason": "Szybciej <b>bardzo</b>."}, "contains"),
        }
        for label, (override, expected) in cases.items():
            with self.subTest(label):
                self.write_entries({**ENTRY, **override})

                with self.assertRaises(CatalogError) as raised:
                    load_optimizations(analyses_dir=self.analyses, catalog=catalog())

                self.assertIn(expected, "\n".join(raised.exception.problems))

    def test_given_the_same_technique_twice_when_loaded_then_it_is_rejected(self):
        self.write_entries(ENTRY, ENTRY)

        with self.assertRaises(CatalogError) as raised:
            load_optimizations(analyses_dir=self.analyses, catalog=catalog())

        self.assertIn("listed twice", "\n".join(raised.exception.problems))


class RenderUnpolarPageTest(UnpolarTestCase):
    def test_given_an_optimization_when_rendered_then_its_row_links_section_engine_and_commit(self):
        self.write_entries(ENTRY)
        optimizations = load_optimizations(analyses_dir=self.analyses, catalog=catalog())

        page = render_unpolar_page(
            template=TEMPLATE, catalog=catalog(), optimizations=optimizations
        )

        section = "ggml-org--llama.cpp.md#t2-fused-prefill-gemm"
        self.assertIn(f'{section}">{TECHNIQUE}</a>', page)
        self.assertIn('<a href="https://github.com/ggml-org/llama.cpp">llama.cpp</a>', page)
        self.assertIn(
            f'href="https://github.com/ggml-org/llama.cpp/commit/{SHA}">0123456</a>', page
        )
        self.assertIn("CPU &amp; Accelerate.", page)
        self.assertTrue(page.startswith("<p>1</p>"))

    def test_given_no_optimizations_when_rendered_then_the_page_says_none_yet(self):
        page = render_unpolar_page(template=TEMPLATE, catalog=catalog(), optimizations=())

        self.assertEqual(page, f"<p>0</p>\n{NO_OPTIMIZATIONS}")


if __name__ == "__main__":
    unittest.main()
