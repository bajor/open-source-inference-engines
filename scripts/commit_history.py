"""Fetch and condense an engine's git history for the inference-engine-analysis skill.

Usage (python3 scripts/commit_history.py ...):
    clone OWNER/NAME             # clone or update the default branch; prints the path
    triage OWNER/NAME            # writes commits.tsv, prints a JSON summary
    show OWNER/NAME SHA          # message, pull request, files and code diff
    verify OWNER/NAME REPORT.md  # the report's commit links exist

The unit of analysis is a mainline commit (git log --first-parent): one squash
commit or one merged pull request, diffed against its first parent. Clones are
blobless with no checkout, so the history costs commits and trees only and file
contents are fetched when `show` needs them. Work files live in
$XDG_CACHE_HOME/inference-engine-analysis/<owner>--<name>/ (default ~/.cache):
outside the catalog repository, and on disk rather than in a RAM-backed /tmp.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from analyses import slug

CACHE_NAME = "inference-engine-analysis"
TSV_NAME = "commits.tsv"
SHORT_SHA_CHARS = 12
MAX_SUBJECT_CHARS = 120
MAX_DIFF_LINES = 400
MAX_PR_BODY_CHARS = 4000
SHOWN_DIRS = 3
RECORD_END = "\x1e"
FIELD_END = "\x1f"
LOG_FORMAT = f"%H{FIELD_END}%cs{FIELD_END}%s{FIELD_END}%b{RECORD_END}"
# Changes that cannot speed up inference by themselves: docs, CI and tests.
DOC_DIRS = frozenset({"docs", "doc"})
CI_DIRS = frozenset({".github", ".buildkite", ".circleci", ".gitlab", ".devcontainer"})
TEST_DIRS = frozenset({"test", "tests", "testing", "unittest", "unittests"})
DOC_SUFFIXES = (".md", ".rst", ".adoc")
DOC_NAMES = ("LICENSE", "NOTICE", "CHANGELOG", "CODEOWNERS", "AUTHORS", "CITATION")
# Hints for ordering the review, not verdicts: every reviewable commit is read.
PERF_WORDS = re.compile(
    r"perf\b|performance|speed|faster|fast[- ]path|optimi[sz]|latency|throughput|ttft|tpot"
    r"|tok(?:ens)?/s|overhead|memory|\boom\b|cach|paged|batch|schedul|kernel|fus(?:e|ed|ion)"
    r"|triton|cutlass|cuda ?graph|compil|flash|sdpa|gemm|gemv|matmul|simd|avx|neon|\bsve\b|\bamx\b"
    r"|vectori[sz]|quant|int[48]|fp[48]|awq|gptq|marlin|speculative|draft|eagle|medusa|\bmtp\b"
    r"|lookahead|prefill|decode|chunked|overlap|async|pipelin|parallel|all-?reduce|nccl|offload"
    r"|mmap|zero[- ]copy|prefetch|pinned|warm ?up|autotun|tuning|benchmark|profil|bandwidth"
    r"|occupancy|coalesc|shared mem|\bmoe\b|expert|\bmla\b|sparse|sliding window|disaggregat|rdma",
    re.IGNORECASE,
)
HOT_PATHS = re.compile(
    r"(?:^|/)(?:kernels?|csrc|cuda|metal|vulkan|shaders?|triton|ops|attention|gemm|ggml[^/]*)/"
    r"|\.(?:cu|cuh|metal|comp|glsl|wgsl|hip|cl|ptx|s|S|asm|mlir)$"
)
DIFF_EXCLUDES = (
    ":(exclude,glob)docs/**",
    ":(exclude,glob)**/*.md",
    ":(exclude,glob)**/test/**",
    ":(exclude,glob)**/tests/**",
    ":(exclude,glob).github/**",
    ":(exclude,glob)**/*.lock",
    ":(exclude,glob)**/package-lock.json",
)
COMMIT_LINK = re.compile(
    r"\[(?P<text>[^\]]*)\]\(https://github\.com/(?P<repo>[\w.-]+/[\w.-]+)/commit/(?P<sha>[0-9a-f]{7,40})\)"
)
HEX = re.compile(r"[0-9a-f]{7,40}")
# GitHub's merge-commit subject; the pull request title is the first body line.
MERGE_SUBJECT = re.compile(r"Merge pull request (#\d+)")


@dataclass(frozen=True)
class Commit:
    sha: str
    day: str
    subject: str
    body: str
    paths: tuple[str, ...]


@dataclass(frozen=True)
class PullRequest:
    number: int
    title: str
    url: str
    body: str


PullRequestLookup = Callable[[str, str], PullRequest | None]


def default_cache() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / CACHE_NAME


def work_dir(cache: Path, repo: str) -> Path:
    return cache / slug(repo=repo)


def clone(repo: str, cache: Path) -> Path:
    """Clone the default branch without blobs or a checkout, or fetch its new commits."""
    target = work_dir(cache=cache, repo=repo) / "repo"
    if (target / ".git").is_dir():
        _git(clone_dir=target, args=["fetch", "--quiet", "--filter=blob:none", "origin"])
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/{repo}.git"
    flags = ["--quiet", "--filter=blob:none", "--no-checkout", "--single-branch"]
    subprocess.run(["git", "clone", *flags, url, str(target)], check=True)
    return target


def analyzed_revision(clone_dir: Path) -> str:
    """The fetched default branch; HEAD only in a repository without a remote."""
    remote_head = "refs/remotes/origin/HEAD"
    found = subprocess.run(
        ["git", "-C", str(clone_dir), "rev-parse", "--verify", "--quiet", remote_head],
        capture_output=True,
        check=False,
    )
    return remote_head if found.returncode == 0 else "HEAD"


def mainline(clone_dir: Path, revision: str) -> list[Commit]:
    """Every first-parent commit, newest first, with the paths it changed."""
    log = _git(
        clone_dir=clone_dir, args=["log", "--first-parent", f"--format={LOG_FORMAT}", revision]
    )
    paths = _paths_by_commit(clone_dir=clone_dir, revision=revision)
    commits: list[Commit] = []
    for record in log.split(RECORD_END)[:-1]:
        sha, day, subject, body = record.lstrip("\n").split(FIELD_END)
        commits.append(Commit(sha, day, subject, body.strip(), paths.get(sha, ())))
    return commits


def _paths_by_commit(clone_dir: Path, revision: str) -> dict[str, tuple[str, ...]]:
    args = ["log", "--first-parent", "--diff-merges=first-parent", "--name-only"]
    log = _git(clone_dir=clone_dir, args=[*args, f"--format={RECORD_END}%H", revision])
    paths: dict[str, tuple[str, ...]] = {}
    for chunk in log.split(RECORD_END)[1:]:
        sha, *names = [line for line in chunk.splitlines() if line]
        paths[sha] = tuple(name.strip('"') for name in names)
    return paths


def status(commit: Commit) -> str:
    if not commit.paths:
        return "skip:empty"
    if all(_is_non_code(path=path) for path in commit.paths):
        return "skip:no-code"
    return "review"


def _is_non_code(path: str) -> bool:
    parts = path.split("/")
    name = parts[-1]
    return (
        parts[0] in DOC_DIRS
        or parts[0] in CI_DIRS
        or any(part in TEST_DIRS for part in parts[:-1])
        or name.startswith("test_")
        or name.rsplit(".", maxsplit=1)[0].endswith(("_test", "_tests"))
        or name.endswith(DOC_SUFFIXES)
        or name.upper().startswith(DOC_NAMES)
    )


def signals(commit: Commit) -> str:
    """W: performance words in the message; H: hot-path files (kernels, shaders, ...)."""
    words = "W" if PERF_WORDS.search(f"{commit.subject}\n{commit.body}") else ""
    hot = "H" if any(HOT_PATHS.search(path) for path in commit.paths) else ""
    return words + hot or "-"


def tsv_row(commit: Commit) -> str:
    subject = _readable_subject(commit=commit).replace("\t", " ")[:MAX_SUBJECT_CHARS]
    fields = [commit.sha[:SHORT_SHA_CHARS], commit.day, status(commit=commit)]
    return "\t".join([*fields, signals(commit=commit), subject, _dirs(paths=commit.paths)])


def _readable_subject(commit: Commit) -> str:
    merge = MERGE_SUBJECT.match(commit.subject)
    title = commit.body.splitlines()[0] if commit.body else ""
    return f"{title} ({merge[1]})" if merge and title else commit.subject


def _dirs(paths: tuple[str, ...]) -> str:
    """The most changed two-level directories and the file count, e.g. 'csrc/attention,vllm(12)'."""
    counts = Counter("/".join(path.split("/")[:2][:-1] or ["."]) for path in paths)
    shown = ",".join(name for name, _ in counts.most_common(SHOWN_DIRS))
    return f"{shown}({len(paths)})"


def triage(repo: str, cache: Path) -> dict[str, object]:
    clone_dir = work_dir(cache=cache, repo=repo) / "repo"
    revision = analyzed_revision(clone_dir=clone_dir)
    commits = mainline(clone_dir=clone_dir, revision=revision)
    rows = ["sha\tdate\tstatus\tsignals\tsubject\tdirs(files)", *map(tsv_row, commits)]
    tsv = work_dir(cache=cache, repo=repo) / TSV_NAME
    tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")
    statuses = Counter(status(commit=commit) for commit in commits)
    reviewed = [commit for commit in commits if status(commit=commit) == "review"]
    return {
        "repo": repo,
        "head": commits[0].sha if commits else None,
        "first_date": commits[-1].day if commits else None,
        "last_date": commits[0].day if commits else None,
        "mainline_commits": len(commits),
        "to_review": statuses["review"],
        "skipped": {name: count for name, count in statuses.items() if name != "review"},
        "to_review_with_signals": sum(signals(commit=c) != "-" for c in reviewed),
        "tsv": str(tsv),
    }


def show(repo: str, cache: Path, sha: str, lookup: PullRequestLookup) -> str:
    """Evidence for one commit: message, pull request, changed files and code diff."""
    clone_dir = work_dir(cache=cache, repo=repo) / "repo"
    full = _git(clone_dir=clone_dir, args=["rev-parse", "--verify", f"{sha}^{{commit}}"]).strip()
    message = _git(clone_dir=clone_dir, args=["show", "-s", "--format=%cs%n%n%B", full])
    first_parent = ["show", "--format=", "--diff-merges=first-parent"]
    files = _git(clone_dir=clone_dir, args=[*first_parent, "--name-status", full])
    diff = _git(
        clone_dir=clone_dir, args=[*first_parent, "--patch", full, "--", ".", *DIFF_EXCLUDES]
    )
    sections = [
        f"commit https://github.com/{repo}/commit/{full}",
        message.strip(),
        _pull_request_section(pull_request=lookup(repo, full)),
        "--- files (vs first parent) ---\n" + files.strip(),
        "--- code diff (docs, tests, CI and lockfiles left out) ---\n" + _truncate(diff, full),
    ]
    return "\n\n".join(sections) + "\n"


def _pull_request_section(pull_request: PullRequest | None) -> str:
    if pull_request is None:
        return "--- pull request: none found ---"
    body = pull_request.body[:MAX_PR_BODY_CHARS]
    more = " [truncated]" if len(pull_request.body) > MAX_PR_BODY_CHARS else ""
    title = f"#{pull_request.number} {pull_request.title} {pull_request.url}"
    return f"--- pull request {title} ---\n{body.strip()}{more}"


def _truncate(diff: str, sha: str) -> str:
    lines = diff.splitlines()
    if len(lines) <= MAX_DIFF_LINES:
        return diff.strip()
    kept = "\n".join(lines[:MAX_DIFF_LINES])
    return f"{kept}\n[{len(lines) - MAX_DIFF_LINES} more lines: git show {sha} -- <path>]"


def github_pull_request(repo: str, sha: str) -> PullRequest | None:
    """The first pull request GitHub associates with the commit, through `gh api`."""
    query = '.[0] // empty | {number, title, url: .html_url, body: (.body // "")}'
    found = subprocess.run(
        ["gh", "api", f"repos/{repo}/commits/{sha}/pulls", "--jq", query],
        capture_output=True,
        text=True,
        check=False,
    )
    if found.returncode != 0 or not found.stdout.strip():
        return None
    data = json.loads(found.stdout)
    return PullRequest(
        number=data["number"], title=data["title"], url=data["url"], body=data["body"]
    )


def verify(repo: str, cache: Path, report: str) -> tuple[list[str], list[str]]:
    """Problems with the commit links in a report, and links to other repos to check by hand."""
    clone_dir = work_dir(cache=cache, repo=repo) / "repo"
    problems: list[str] = []
    elsewhere: list[str] = []
    links = list(COMMIT_LINK.finditer(report))
    for link in links:
        if link["repo"].casefold() != repo.casefold():
            elsewhere.append(f"{link['repo']}@{link['sha']}")
        else:
            problems += _link_problems(clone_dir=clone_dir, text=link["text"], sha=link["sha"])
    if not links:
        problems.append(f"the report links no commit of {repo}")
    return problems, elsewhere


def _link_problems(clone_dir: Path, text: str, sha: str) -> list[str]:
    exists = subprocess.run(
        ["git", "-C", str(clone_dir), "cat-file", "-e", f"{sha}^{{commit}}"],
        capture_output=True,
        check=False,
    )
    if exists.returncode != 0:
        return [f"{sha} is not a commit of this repository"]
    label = text.strip("`")
    if HEX.fullmatch(label) and not sha.startswith(label):
        return [f"link text {label} does not match {sha}"]
    return []


def _git(clone_dir: Path, args: list[str]) -> str:
    return subprocess.run(
        ["git", "-C", str(clone_dir), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    ).stdout


def main(
    argv: list[str] | None = None,
    cache: Path | None = None,
    lookup: PullRequestLookup = github_pull_request,
) -> int:
    args = _parse_args(argv=argv)
    cache = cache or default_cache()
    try:
        return _run(args=args, cache=cache, lookup=lookup)
    except subprocess.CalledProcessError as error:
        print(f"git failed: {' '.join(error.cmd)}\n{error.stderr or ''}", file=sys.stderr)
        return 1


def _run(args: argparse.Namespace, cache: Path, lookup: PullRequestLookup) -> int:
    if args.command == "clone":
        print(clone(repo=args.repo, cache=cache))
    elif args.command == "triage":
        print(json.dumps(triage(repo=args.repo, cache=cache), indent=2))
    elif args.command == "show":
        print(show(repo=args.repo, cache=cache, sha=args.sha, lookup=lookup), end="")
    else:
        text = Path(args.report).read_text(encoding="utf-8")
        problems, elsewhere = verify(repo=args.repo, cache=cache, report=text)
        for link in elsewhere:
            print(f"not checked (another repository): {link}")
        print("\n".join(problems) if problems else "Commit links OK.")
        return 1 if problems else 0
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Condense an engine's git history.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("clone", "clone the default branch without blobs, or fetch new commits"),
        ("triage", "list every mainline commit in commits.tsv"),
        ("show", "print the evidence for one commit"),
        ("verify", "check that a report's commit links exist"),
    ]:
        command = commands.add_parser(name, help=help_text)
        command.add_argument("repo", help="OWNER/NAME, as in the catalog")
        if name == "show":
            command.add_argument("sha")
        if name == "verify":
            command.add_argument("report", help="path of the report Markdown file")
    return parser.parse_args(argv)


if __name__ == "__main__":
    sys.exit(main())
