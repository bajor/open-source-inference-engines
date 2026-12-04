"""Behavior of the generated README section and of the README freshness check."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import build
from catalog import Catalog, Category, Engine
from readme import END_MARKER, START_MARKER, update_readme
from samples import LLAMA_CPP, VLLM, toml_table

# The generated "Projekty spoza katalogu" section links to this hand-written heading.
CRITERIA_HEADING = "## Kryteria włączenia\n"
EMPTY_README = f"{START_MARKER}\n{END_MARKER}\n\n{CRITERIA_HEADING}"


def servers_catalog(title: str, engines: tuple[Engine, ...]) -> Catalog:
    servers = Category(id="servers", title=title, description="Test.", order=1, engines=engines)
    return Catalog(categories=(servers,), excluded=())


class UpdateReadmeTest(unittest.TestCase):
    def setUp(self):
        engines = (
            Engine(**VLLM),
            Engine(**LLAMA_CPP, superseded_by="vllm-project/vllm"),
            Engine(
                **{**VLLM, "name": "Hidden", "repo": "acme/hidden"}, unavailable="Gone private."
            ),
        )
        self.catalog = servers_catalog(title="Servers", engines=engines)

    def test_given_text_around_markers_when_updated_then_only_the_marked_part_changes(self):
        text = f"# Title\n\n{START_MARKER}\nstale list\n{END_MARKER}\n\n{CRITERIA_HEADING}"

        updated = update_readme(text=text, catalog=self.catalog)

        self.assertTrue(updated.startswith(f"# Title\n\n{START_MARKER}\n"))
        self.assertTrue(updated.endswith(f"\n{END_MARKER}\n\n{CRITERIA_HEADING}"))
        self.assertNotIn("stale list", updated)

    def test_given_an_updated_readme_when_updated_again_then_it_is_unchanged(self):
        once = update_readme(text=EMPTY_README, catalog=self.catalog)

        self.assertEqual(update_readme(text=once, catalog=self.catalog), once)

    def test_given_an_engine_when_rendered_then_its_row_links_to_the_repo(self):
        readme = update_readme(text=EMPTY_README, catalog=self.catalog)

        self.assertIn("| [vLLM](https://github.com/vllm-project/vllm) |", readme)

    def test_given_a_polish_category_title_when_rendered_then_contents_link_to_its_anchor(self):
        catalog = servers_catalog(title="Przeglądarki", engines=(Engine(**VLLM),))

        readme = update_readme(text=EMPTY_README, catalog=catalog)

        self.assertIn("- [Przeglądarki](#przeglądarki)", readme)

    def test_given_engine_notes_when_rendered_then_the_row_shows_them(self):
        readme = update_readme(text=EMPTY_README, catalog=self.catalog)

        self.assertIn("Następca: [vLLM](https://github.com/vllm-project/vllm).", readme)
        self.assertIn("**Repozytorium niedostępne:** Gone private.", readme)

    def test_given_a_heading_with_inline_markdown_when_updated_then_it_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "plain text: _Beta_"):
            update_readme(text=f"## _Beta_\n\n{EMPTY_README}", catalog=self.catalog)

    def test_given_headings_and_links_in_fenced_code_when_updated_then_they_are_ignored(self):
        sample = "```md\n## Contents\n[y](#missing)\n```\n"

        updated = update_readme(text=f"{sample}\n{EMPTY_README}", catalog=self.catalog)

        self.assertIn(sample, updated)

    def test_given_a_name_with_emphasis_characters_when_rendered_then_they_are_escaped(self):
        catalog = servers_catalog(title="Servers", engines=(Engine(**{**VLLM, "name": "ik_vllm"}),))

        readme = update_readme(text=EMPTY_README, catalog=catalog)

        self.assertIn("[ik\\_vllm](https://github.com/vllm-project/vllm)", readme)

    def test_given_a_readme_without_the_end_marker_when_updated_then_it_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "once each"):
            update_readme(text=f"{START_MARKER}\n\n{CRITERIA_HEADING}", catalog=self.catalog)

    def test_given_a_link_to_a_missing_heading_when_updated_then_it_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing headings: rules"):
            update_readme(text=f"See [the rules](#rules).\n\n{EMPTY_README}", catalog=self.catalog)

    def test_given_a_title_that_repeats_a_readme_heading_when_updated_then_it_is_rejected(self):
        catalog = servers_catalog(title="License", engines=(Engine(**VLLM),))

        with self.assertRaisesRegex(ValueError, "share anchors: license"):
            update_readme(text=f"{EMPTY_README}\n## License\n", catalog=catalog)


class BuildCheckTest(unittest.TestCase):
    def write_data(self, root: Path) -> None:
        (root / "engines").mkdir()
        servers = toml_table(header="", values={"title": "S", "description": "T.", "order": 1})
        engine = toml_table(header="[[engine]]", values=VLLM)
        (root / "engines" / "servers.toml").write_text(f"{servers}\n{engine}\n")
        (root / "excluded.toml").write_text("")

    def test_given_a_stale_readme_when_rebuilt_then_the_check_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write_data(root=root)
            readme = root / "README.md"
            readme.write_text(EMPTY_README)

            with contextlib.redirect_stdout(io.StringIO()):
                statuses = [
                    build.main(
                        argv=argv, data_dir=root, readme_path=readme, analyses_dir=root / "analyses"
                    )
                    for argv in ([], ["--check"])
                ]

            self.assertEqual(statuses, [0, 0])

    def test_given_a_stale_readme_when_checked_then_the_build_fails_and_keeps_the_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write_data(root=root)
            readme = root / "README.md"
            readme.write_text(EMPTY_README)
            errors = io.StringIO()

            with contextlib.redirect_stderr(errors):
                status = build.main(
                    argv=["--check"],
                    data_dir=root,
                    readme_path=readme,
                    analyses_dir=root / "analyses",
                )

            self.assertEqual((status, readme.read_text()), (1, EMPTY_README))
            self.assertIn("out of date", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
