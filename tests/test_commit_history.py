"""Behavior of scripts/commit_history.py on a local git history (no network)."""

import contextlib
import io
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import commit_history
from commit_history import PullRequest

REPO = "acme/engine"
GIT_ENV = {
    **os.environ,
    "GIT_AUTHOR_NAME": "Test",
    "GIT_AUTHOR_EMAIL": "test@example.com",
    "GIT_COMMITTER_NAME": "Test",
    "GIT_COMMITTER_EMAIL": "test@example.com",
    "GIT_AUTHOR_DATE": "2026-01-02T03:04:05Z",
    "GIT_COMMITTER_DATE": "2026-01-02T03:04:05Z",
}


def git(repo_dir: Path, *args: str) -> str:
    command = ["git", "-C", str(repo_dir), "-c", "commit.gpgsign=false", *args]
    return subprocess.run(command, capture_output=True, text=True, check=True, env=GIT_ENV).stdout


def commit_file(repo_dir: Path, path: str, text: str, message: str) -> str:
    (repo_dir / path).parent.mkdir(parents=True, exist_ok=True)
    (repo_dir / path).write_text(text)
    git(repo_dir, "add", path)
    git(repo_dir, "commit", "--quiet", "-m", message)
    return git(repo_dir, "rev-parse", "HEAD").strip()


class HistoryTestCase(unittest.TestCase):
    """A clone in the cache: a kernel change, a docs-only change and a merged branch."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name)
        self.repo_dir = self.cache / "acme--engine" / "repo"
        self.repo_dir.mkdir(parents=True)
        git(self.repo_dir, "init", "--quiet", "--initial-branch=main")
        self.kernel = commit_file(
            self.repo_dir, "src/kernels/attn.cu", "fused\n", "Fuse attention kernel for decode"
        )
        commit_file(self.repo_dir, "docs/guide.md", "usage\n", "Document usage")
        git(self.repo_dir, "switch", "--quiet", "-c", "feature")
        commit_file(self.repo_dir, "src/scheduler.py", "batch\n", "wip")
        commit_file(self.repo_dir, "tests/test_scheduler.py", "ok\n", "add tests")
        git(self.repo_dir, "switch", "--quiet", "main")
        merge_message = "Merge pull request #7 from acme/feature\n\nContinuous batching scheduler"
        git(self.repo_dir, "merge", "--quiet", "--no-ff", "-m", merge_message, "feature")
        self.merge = git(self.repo_dir, "rev-parse", "HEAD").strip()

    def run_tool(self, *argv: str, pull_request: PullRequest | None = None) -> tuple[int, str]:
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            code = commit_history.main(
                argv=list(argv), cache=self.cache, lookup=lambda repo, sha: pull_request
            )
        return code, output.getvalue()


class TriageTest(HistoryTestCase):
    def test_given_a_history_with_a_merged_branch_when_triaged_then_each_mainline_commit_is_a_row(
        self,
    ):
        code, _ = self.run_tool("triage", REPO)

        rows = (self.cache / "acme--engine" / "commits.tsv").read_text().splitlines()[1:]
        self.assertEqual(code, 0)
        self.assertEqual(
            [row.split("\t")[2:5] for row in rows],
            [
                ["review", "W", "Continuous batching scheduler (#7)"],
                ["skip:no-code", "-", "Document usage"],
                ["review", "WH", "Fuse attention kernel for decode"],
            ],
        )


class ShowTest(HistoryTestCase):
    def test_given_a_merged_pull_request_when_shown_then_the_evidence_leaves_out_test_diffs(self):
        pull_request = PullRequest(number=7, title="Scheduler", url="https://x/7", body="2x faster")

        code, output = self.run_tool("show", REPO, self.merge[:7], pull_request=pull_request)

        self.assertEqual(code, 0)
        self.assertIn(f"commit https://github.com/{REPO}/commit/{self.merge}", output)
        self.assertIn("--- pull request #7 Scheduler https://x/7 ---\n2x faster", output)
        self.assertIn("A\ttests/test_scheduler.py", output)
        self.assertIn("+++ b/src/scheduler.py", output)
        self.assertNotIn("+++ b/tests/test_scheduler.py", output)


class VerifyTest(HistoryTestCase):
    def test_given_report_links_when_verified_then_only_wrong_commits_are_reported(self):
        url = f"https://github.com/{REPO}/commit"
        missing = "0" * 40
        report = Path(self.cache / "report.md")
        report.write_text(
            f"[`{self.kernel[:7]}`]({url}/{self.kernel}) [`{self.kernel[:7]}`]({url}/{self.merge})"
            f" [`0000000`]({url}/{missing}) [x](https://github.com/other/repo/commit/{missing})"
        )

        code, output = self.run_tool("verify", REPO, str(report))

        self.assertEqual(code, 1)
        self.assertIn(f"link text {self.kernel[:7]} does not match {self.merge}", output)
        self.assertIn(f"{missing} is not a commit of this repository", output)
        self.assertIn(f"not checked (another repository): other/repo@{missing}", output)
        self.assertEqual(output.count("\n"), 3)


if __name__ == "__main__":
    unittest.main()
