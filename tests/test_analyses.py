"""Behavior of the analysis queue (analyses/README.md) and of `analyses.py check`."""

import contextlib
import io
import json
import tempfile
import unittest
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path

import analyses
from samples import LLAMA_CPP, VLLM, toml_table

TODAY = date(2026, 12, 5)
HEAD = "0123456789abcdef0123456789abcdef01234567"
LLAMA_REPORT = "ggml-org--llama.cpp.md"
FIGURE = "ggml-org--llama.cpp/t1.svg"
SVG_HEAD = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><title>T1</title>'
APHRODITE = {**VLLM, "name": "Aphrodite", "repo": "aphrodite-engine/aphrodite-engine"}
MLX_LM = {**VLLM, "name": "MLX LM", "repo": "ml-explore/mlx-lm"}


class QueueTestCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name) / "data"
        self.analyses = Path(tmp.name) / "analyses"
        self.write_catalog(categories={"Serwery": [VLLM, LLAMA_CPP]})

    def write_catalog(self, categories: Mapping[str, Sequence[Mapping[str, str]]]) -> None:
        engines_dir = self.data / "engines"
        engines_dir.mkdir(parents=True, exist_ok=True)
        for path in engines_dir.glob("*.toml"):
            path.unlink()
        for order, (title, engines) in enumerate(categories.items(), start=1):
            header = toml_table(
                header="", values={"title": title, "description": "T.", "order": order}
            )
            tables = [toml_table(header="[[engine]]", values=engine) for engine in engines]
            (engines_dir / f"c{order}.toml").write_text("\n".join([header, *tables]) + "\n")
        (self.data / "excluded.toml").write_text("")

    def run_queue(self, *argv: str) -> tuple[int, str]:
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            code = analyses.main(
                argv=list(argv), analyses_dir=self.analyses, data_dir=self.data, today=TODAY
            )
        return code, output.getvalue()

    def next_engine(self) -> dict[str, str] | None:
        code, output = self.run_queue("next")
        self.assertEqual(code, 0, output)
        return json.loads(output)["engine"]

    def queue(self) -> str:
        return (self.analyses / "README.md").read_text(encoding="utf-8")

    def analyze_llama_cpp(self, report: str = f"![T1]({FIGURE})\n") -> None:
        """Write a report with one figure and check llama.cpp off, as the skill does."""
        self.next_engine()
        (self.analyses / LLAMA_REPORT).write_text(report, encoding="utf-8")
        (self.analyses / "ggml-org--llama.cpp").mkdir()
        self.write_figure(body='<rect fill="url(\'#g\')" width="5" height="5"/>')
        code, output = self.run_queue("done", "ggml-org/llama.cpp", "--head", HEAD)
        self.assertEqual(code, 0, output)

    def write_figure(self, body: str, head: str = SVG_HEAD) -> None:
        (self.analyses / FIGURE).write_text(f"{head}{body}</svg>", encoding="utf-8")


class NextTest(QueueTestCase):
    def test_given_no_queue_when_next_runs_then_it_lists_the_catalog_and_returns_the_first(self):
        engine = self.next_engine()

        self.assertEqual(engine and engine["report"], f"analyses/{LLAMA_REPORT}")
        self.assertIn("## Serwery\n\n- [ ] llama.cpp — `ggml-org/llama.cpp`\n", self.queue())
        self.assertIn("- [ ] vLLM — `vllm-project/vllm`\n", self.queue())

    def test_given_the_first_engine_analyzed_when_next_runs_then_it_returns_the_second(self):
        self.analyze_llama_cpp()

        engine = self.next_engine()

        self.assertEqual(engine and engine["name"], "vLLM")

    def test_given_every_engine_checked_off_when_next_runs_then_no_engine_is_returned(self):
        self.analyze_llama_cpp()
        self.run_queue("skip", "vllm-project/vllm", "--reason", "repozytorium jest prywatne")

        self.assertIsNone(self.next_engine())

    def test_given_new_catalog_engines_when_next_runs_then_they_join_the_end_of_their_category(
        self,
    ):
        self.next_engine()
        self.write_catalog(categories={"Serwery": [VLLM, LLAMA_CPP, APHRODITE], "Apple": [MLX_LM]})

        self.next_engine()

        servers = "- [ ] llama.cpp — `ggml-org/llama.cpp`\n- [ ] vLLM — `vllm-project/vllm`\n"
        added = "- [ ] Aphrodite — `aphrodite-engine/aphrodite-engine`\n"
        self.assertIn(servers + added, self.queue())
        self.assertTrue(self.queue().endswith("## Apple\n\n- [ ] MLX LM — `ml-explore/mlx-lm`\n"))

    def test_given_engines_that_left_the_catalog_when_next_runs_then_only_analyzed_ones_stay(self):
        self.analyze_llama_cpp()
        self.write_catalog(categories={"Serwery": [APHRODITE]})

        self.next_engine()

        self.assertIn("[llama.cpp](ggml-org--llama.cpp.md)", self.queue())
        self.assertNotIn("vllm-project/vllm", self.queue())


class MarkTest(QueueTestCase):
    def test_given_a_written_report_when_done_runs_then_the_item_links_it_with_date_and_head(self):
        self.analyze_llama_cpp()

        done = "- [x] [llama.cpp](ggml-org--llama.cpp.md) — `ggml-org/llama.cpp` — 2026-12-05"
        self.assertIn(f"{done}, HEAD `0123456`\n", self.queue())

    def test_given_no_report_when_done_runs_then_it_fails_and_the_item_stays_open(self):
        self.next_engine()

        code, _ = self.run_queue("done", "ggml-org/llama.cpp", "--head", HEAD)

        self.assertEqual(code, 1)
        self.assertIn("- [ ] llama.cpp — `ggml-org/llama.cpp`\n", self.queue())

    def test_given_an_engine_that_cannot_be_analyzed_when_skipped_then_next_moves_past_it(self):
        self.next_engine()

        self.run_queue("skip", "ggml-org/llama.cpp", "--reason", "repozytorium jest prywatne")

        self.assertIn("— pominięte 2026-12-05: repozytorium jest prywatne\n", self.queue())
        engine = self.next_engine()
        self.assertEqual(engine and engine["name"], "vLLM")


class CheckTest(QueueTestCase):
    def test_given_an_analyzed_engine_with_a_safe_figure_when_checked_then_it_passes(self):
        self.analyze_llama_cpp()

        code, output = self.run_queue("check")

        self.assertEqual((code, output), (0, "Analyses OK.\n"))

    def test_given_a_broken_analysis_when_checked_then_the_problem_is_reported(self):
        cases = {
            "report missing from the queue": (
                lambda: (self.analyses / "acme--other.md").write_text("x"),
                "acme--other.md: not linked",
            ),
            "figure that does not exist": (
                lambda: (self.analyses / LLAMA_REPORT).write_text("![T2](missing/t2.svg)"),
                "figure missing/t2.svg must be an existing SVG",
            ),
            "figure outside analyses/": (
                lambda: (self.analyses / LLAMA_REPORT).write_text("![T](https://x.org/t.svg)"),
                "must be an existing SVG in analyses/",
            ),
            "script": (lambda: self.write_figure(body="<script>alert(1)</script>"), "<script>"),
            "event handler": (lambda: self.write_figure(body='<rect onclick="x()"/>'), "onclick"),
            "outside link": (
                lambda: self.write_figure(body='<image href="https://x.org/a.png"/>'),
                "leaves the figure",
            ),
            "outside url()": (
                lambda: self.write_figure(body="<rect style=\"fill:url('https://x.org/p')\"/>"),
                "url() may only point inside",
            ),
            "no title": (
                lambda: self.write_figure(body="", head=SVG_HEAD.replace("<title>T1</title>", "")),
                "needs a <title>",
            ),
            "entity declaration": (
                lambda: self.write_figure(
                    body="", head='<!DOCTYPE svg [<!ENTITY a "b">]>' + SVG_HEAD
                ),
                "ENTITY",
            ),
            "malformed queue item": (
                lambda: (self.analyses / "README.md").write_text(self.queue() + "- [x] broken\n"),
                "README.md line",
            ),
        }
        for label, (break_it, expected) in cases.items():
            with self.subTest(label):
                self.setUp()
                self.analyze_llama_cpp()
                break_it()

                code, output = self.run_queue("check")

                self.assertEqual(code, 1)
                self.assertIn(expected, output)


if __name__ == "__main__":
    unittest.main()
