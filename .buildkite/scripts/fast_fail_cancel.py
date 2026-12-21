# SPDX-License-Identifier: Apache-2.0
"""Fast-Fail & Cancel: stop sibling CI runs on first required-check failure.

Supports bidirectional cancellation using only the Python standard library:
- Cancels sibling GitHub Actions workflow runs for the same commit (PR events).
- Cancels sibling Buildkite builds for the same commit (and PR number when set).
"""

# Standard
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

PROTECTED_BRANCHES = {"dev", "main", "master"}
CANCELLABLE_GHA_STATES = {"in_progress", "queued", "waiting", "pending", "requested"}
CANCELLABLE_BK_STATES = {"running", "scheduled", "failing", "creating"}
MAX_API_PAGES = 20
JsonValue = dict[str, object] | list[object] | str | None


def get_token_buildkite(explicit_token: str | None) -> str | None:
    """Retrieve Buildkite API token from CLI argument or environment.

    Args:
        explicit_token: Explicit token passed via CLI flag, if any.

    Returns:
        Resolved Buildkite API token, or None if unavailable.
    """
    if explicit_token:
        return explicit_token
    return os.environ.get("BUILDKITE_API_TOKEN") or os.environ.get("BK_TOKEN")


def get_token_github(explicit_token: str | None) -> str | None:
    """Retrieve GitHub token from CLI argument or environment.

    Args:
        explicit_token: Explicit token passed via CLI flag, if any.

    Returns:
        Resolved GitHub token, or None if unavailable.
    """
    if explicit_token:
        return explicit_token
    return os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")


def _normalize_pr_number(raw: str | None) -> str | None:
    """Normalize PR number, ignoring empty or Buildkite 'false'/'0' sentinels.

    Args:
        raw: Raw PR number string from CLI or environment.

    Returns:
        Normalized numeric PR string, or None when unset/sentinel.
    """
    if not raw:
        return None
    val = str(raw).strip()
    if not val or val.lower() in {"false", "0", "none", "null"}:
        return None
    return val


def _emit_warning(msg: str) -> None:
    """Print warning and emit GHA/Buildkite annotations when running in CI.

    Args:
        msg: Warning message to display and annotate.
    """
    print(f"  [WARN] {msg}")
    if os.environ.get("GITHUB_ACTIONS") == "true":
        print(f"::warning::{msg}")
    if os.environ.get("BUILDKITE") == "true":
        try:
            subprocess.run(
                [
                    "buildkite-agent",
                    "annotate",
                    "--style",
                    "warning",
                    "--context",
                    "fast-fail-cancel",
                    msg,
                ],
                check=False,
                timeout=5,
            )
        except (OSError, subprocess.SubprocessError):
            pass


def _http_request(
    url: str,
    method: str = "GET",
    token: str | None = None,
    auth_header_prefix: str = "Bearer ",
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 30,
    retries: int = 3,
) -> tuple[int, JsonValue]:
    """Send an HTTP request using urllib with retry on transient network errors.

    Args:
        url: Target HTTP endpoint URL.
        method: HTTP verb (e.g. GET, POST, PUT).
        token: Optional bearer/token credential.
        auth_header_prefix: Prefix placed before token in Authorization header.
        data: Optional request body bytes.
        headers: Optional extra HTTP headers.
        timeout: Per-request socket timeout in seconds.
        retries: Maximum attempts on transient network errors.

    Returns:
        Tuple of (http_status_or_-1, parsed_json_or_text_or_none).
    """
    req_headers = {
        "Accept": "application/json",
        "User-Agent": "LMCache-CI-FastFail",
    }
    if token:
        req_headers["Authorization"] = f"{auth_header_prefix}{token}"
    if headers:
        req_headers.update(headers)

    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    last_err = ""
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                status_code = response.getcode()
                body = response.read()
                if body:
                    try:
                        return status_code, json.loads(body.decode("utf-8"))
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        return status_code, body.decode("utf-8", errors="replace")
                return status_code, None
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            return e.code, body
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last_err = str(e)
            if attempt < retries - 1:
                time.sleep(1.0)
                continue
            return -1, last_err
    return -1, last_err


def _is_unique_open_pr(
    repo: str,
    token: str,
    head_repo: str,
    head_branch: str,
    expected_pr: str,
) -> bool:
    """Verify expected_pr is the sole open PR for (head_repo, head_branch).

    Args:
        repo: Target GitHub repository in owner/name format.
        token: GitHub token for reading open pull requests.
        head_repo: Head repository full_name (owner/name).
        head_branch: Head branch ref name.
        expected_pr: Expected pull request number string.

    Returns:
        True only when the API confirms expected_pr is uniquely open for that head.
    """
    if "/" not in head_repo:
        return False
    owner = head_repo.split("/", 1)[0]
    head_param = urllib.parse.quote(f"{owner}:{head_branch}", safe="")
    url = (
        f"https://api.github.com/repos/{repo}/pulls"
        f"?state=open&head={head_param}&per_page=100"
    )
    status_code, resp = _http_request(url, token=token, auth_header_prefix="token ")
    if status_code != 200 or not isinstance(resp, list):
        print(
            f"  [WARN] Cannot verify unique open PR for {head_repo}:{head_branch} "
            f"(HTTP {status_code}); failing closed."
        )
        return False
    open_prs = {
        str(p.get("number"))
        for p in resp
        if isinstance(p, dict) and p.get("number") is not None
    }
    if len(resp) >= 100 or open_prs != {expected_pr}:
        print(
            f"  -> Skipping fallback match for {head_repo}:{head_branch}: "
            f"open PRs={sorted(open_prs)} (expected uniquely #{expected_pr})"
        )
        return False
    return True


def cancel_github_actions(
    commit_sha: str,
    repo: str,
    token: str,
    current_run_id: str | None,
    pr_number: str | None = None,
    head_repo: str | None = None,
    head_branch: str | None = None,
    dry_run: bool = False,
    reason: str = "",
) -> list[dict[str, object]]:
    """Find and cancel sibling pull_request GitHub Actions runs for commit_sha.

    Args:
        commit_sha: Git commit SHA to match against workflow runs.
        repo: GitHub repository in owner/name format.
        token: GitHub token with actions:write permission.
        current_run_id: Current workflow run ID to exclude from cancellation.
        pr_number: Optional PR number to filter matching runs.
        head_repo: Expected head repository full_name when pull_requests is empty.
        head_branch: Expected head branch name when pull_requests is empty.
        dry_run: When True, log planned cancellations without mutating.
        reason: Human-readable cancellation reason for logs.

    Returns:
        List of run metadata dictionaries that were (or would be) cancelled.
    """
    print(
        f"\n[Fast-Fail] Querying GitHub Actions runs for commit "
        f"{commit_sha[:8]} in {repo}..."
    )
    cancelled: list[dict[str, object]] = []
    runs: list[dict[str, object]] = []
    norm_pr = _normalize_pr_number(pr_number)
    norm_head_repo = head_repo.strip() if head_repo else None
    norm_head_branch = head_branch.strip() if head_branch else None

    # Query once without status filter so runs transitioning queued -> in_progress
    # between paginated requests are not missed; filter status client-side.
    for page in range(1, MAX_API_PAGES + 1):
        url = (
            f"https://api.github.com/repos/{repo}/actions/runs"
            f"?head_sha={commit_sha}&event=pull_request&per_page=100&page={page}"
        )
        status_code, resp = _http_request(url, token=token, auth_header_prefix="token ")
        if status_code in (401, 403):
            _emit_warning(
                f"GitHub token unauthorized (HTTP {status_code}) listing PR runs."
            )
            break
        if status_code != 200 or not isinstance(resp, dict):
            print(
                f"  [WARN] Failed to list GHA runs page {page} "
                f"(HTTP {status_code}): {resp}"
            )
            break
        raw_runs = resp.get("workflow_runs")
        if not isinstance(raw_runs, list):
            break
        runs.extend(r for r in raw_runs if isinstance(r, dict))
        total_count = resp.get("total_count")
        if len(raw_runs) < 100 or (
            isinstance(total_count, int) and len(runs) >= total_count
        ):
            break

    unique_runs = {str(r.get("id")): r for r in runs if r.get("id")}
    unique_open_pr_ok: bool | None = None

    for run_id_str, run in unique_runs.items():
        if run.get("status") not in CANCELLABLE_GHA_STATES:
            continue

        if current_run_id and run_id_str == str(current_run_id):
            print(
                f"  -> Skipping current runner run ID: {run_id_str} ({run.get('name')})"
            )
            continue

        # Fail closed: only cancel explicit pull_request runs.
        event = run.get("event")
        if event != "pull_request":
            print(
                f"  -> Skipping non-PR event '{event}': "
                f"run {run_id_str} ({run.get('name')})"
            )
            continue

        raw_prs = run.get("pull_requests")
        run_prs = (
            [p for p in raw_prs if isinstance(p, dict)]
            if isinstance(raw_prs, list)
            else []
        )
        branch = run.get("head_branch")
        head_repo_obj = run.get("head_repository")
        run_head_repo = (
            head_repo_obj.get("full_name") if isinstance(head_repo_obj, dict) else None
        )

        if norm_pr:
            if run_prs:
                pr_nums = {
                    str(p.get("number")) for p in run_prs if p.get("number") is not None
                }
                if pr_nums and norm_pr not in pr_nums:
                    print(
                        f"  -> Skipping run {run_id_str} for PR(s) {sorted(pr_nums)} "
                        f"(expected PR #{norm_pr})"
                    )
                    continue
                if not pr_nums:
                    print(
                        f"  -> Skipping run {run_id_str}: pull_requests missing numbers"
                    )
                    continue
            else:
                # GitHub often returns pull_requests: [] even for pull_request runs.
                # Verify exact head_repository + head_branch match AND that norm_pr
                # is the sole open PR for that head (different base branches can share
                # the same head repo/branch/SHA).
                if (
                    not norm_head_repo
                    or not norm_head_branch
                    or run_head_repo != norm_head_repo
                    or branch != norm_head_branch
                ):
                    print(
                        f"  -> Skipping run {run_id_str}: cannot verify PR #{norm_pr} "
                        f"(head_repo={run_head_repo!r}, head_branch={branch!r})"
                    )
                    continue
                if unique_open_pr_ok is None:
                    unique_open_pr_ok = _is_unique_open_pr(
                        repo=repo,
                        token=token,
                        head_repo=norm_head_repo,
                        head_branch=norm_head_branch,
                        expected_pr=norm_pr,
                    )
                if not unique_open_pr_ok:
                    continue

        if branch in PROTECTED_BRANCHES and not run_prs:
            print(f"  -> Skipping protected branch {branch}: run {run_id_str}")
            continue

        run_info: dict[str, object] = {
            "id": run_id_str,
            "name": run.get("name"),
            "status": run.get("status"),
            "url": run.get("html_url"),
        }

        if dry_run:
            print(
                f"  [DRY-RUN] Would cancel GHA run {run_id_str}: "
                f"{run.get('name')} ({run.get('html_url')})"
            )
            cancelled.append(run_info)
        else:
            cancel_url = (
                f"https://api.github.com/repos/{repo}/actions/runs/{run_id_str}/cancel"
            )
            c_status, c_resp = _http_request(
                cancel_url,
                method="POST",
                token=token,
                auth_header_prefix="token ",
            )
            if c_status in (200, 202):
                print(
                    f"  [CANCELLED] GHA run {run_id_str}: {run.get('name')} ({reason})"
                )
                cancelled.append(run_info)
            elif c_status in (401, 403):
                _emit_warning(
                    f"GitHub token lacks permission to cancel run {run_id_str} "
                    f"(HTTP {c_status}): {c_resp}"
                )
            else:
                print(
                    f"  [WARN] Failed to cancel GHA run {run_id_str} "
                    f"(HTTP {c_status}): {c_resp}"
                )

    return cancelled


def cancel_buildkite_builds(
    commit_sha: str,
    org: str,
    token: str,
    current_build_id: str | None,
    pr_number: str | None = None,
    dry_run: bool = False,
    reason: str = "",
) -> list[dict[str, object]]:
    """Find and cancel sibling PR Buildkite builds for commit_sha.

    Args:
        commit_sha: Git commit SHA to match against Buildkite builds.
        org: Buildkite organization slug.
        token: Buildkite API token with write_builds permission.
        current_build_id: Current Buildkite build UUID to exclude.
        pr_number: Optional PR number to filter matching builds.
        dry_run: When True, log planned cancellations without mutating.
        reason: Human-readable cancellation reason for logs.

    Returns:
        List of build metadata dictionaries that were (or would be) cancelled.
    """
    print(
        f"\n[Fast-Fail] Querying Buildkite builds for commit "
        f"{commit_sha[:8]} in org '{org}'..."
    )
    cancelled: list[dict[str, object]] = []
    norm_pr = _normalize_pr_number(pr_number)

    state_params = "&".join(
        f"state[]={state}" for state in sorted(CANCELLABLE_BK_STATES)
    )
    builds: list[dict[str, object]] = []
    for page in range(1, MAX_API_PAGES + 1):
        url = (
            f"https://api.buildkite.com/v2/organizations/{org}/builds"
            f"?commit={commit_sha}&{state_params}&per_page=100&page={page}"
        )
        status_code, resp = _http_request(url, token=token)
        if status_code in (401, 403):
            _emit_warning(
                f"Buildkite token unauthorized (HTTP {status_code}) listing builds."
            )
            return cancelled
        if status_code != 200 or not isinstance(resp, list):
            print(
                f"  [WARN] Failed to list Buildkite builds page {page} "
                f"(HTTP {status_code}): {resp}"
            )
            break
        builds.extend(b for b in resp if isinstance(b, dict))
        if len(resp) < 100:
            break

    for build in builds:
        state = build.get("state")
        if state not in CANCELLABLE_BK_STATES:
            continue

        build_id = str(build.get("id"))
        build_num = build.get("number")
        pipeline_obj = build.get("pipeline")
        pipeline = (
            str(pipeline_obj.get("slug", "unknown"))
            if isinstance(pipeline_obj, dict)
            else "unknown"
        )
        branch = build.get("branch")
        web_url = build.get("web_url")
        build_pr = build.get("pull_request")
        raw_pr_id = build_pr.get("id") if isinstance(build_pr, dict) else None
        build_pr_id = str(raw_pr_id) if raw_pr_id is not None else None

        if current_build_id and build_id == str(current_build_id):
            print(f"  -> Skipping current Buildkite build: #{build_num} ({pipeline})")
            continue

        if not build_pr_id:
            print(
                f"  -> Skipping non-PR Buildkite build: "
                f"#{build_num} ({pipeline}, branch={branch})"
            )
            continue

        if norm_pr and build_pr_id != norm_pr:
            print(
                f"  -> Skipping build #{build_num} for PR #{build_pr_id} "
                f"(expected PR #{norm_pr})"
            )
            continue

        build_info: dict[str, object] = {
            "id": build_id,
            "number": build_num,
            "pipeline": pipeline,
            "web_url": web_url,
        }

        if dry_run:
            print(
                f"  [DRY-RUN] Would cancel Buildkite build #{build_num} "
                f"({pipeline}): {web_url}"
            )
            cancelled.append(build_info)
        else:
            cancel_url = (
                f"https://api.buildkite.com/v2/organizations/{org}"
                f"/pipelines/{pipeline}/builds/{build_num}/cancel"
            )
            c_status, c_resp = _http_request(cancel_url, method="PUT", token=token)
            if c_status in (200, 202):
                print(
                    f"  [CANCELLED] Buildkite build #{build_num} "
                    f"({pipeline}) ({reason})"
                )
                cancelled.append(build_info)
            elif c_status in (401, 403):
                _emit_warning(
                    f"Buildkite token lacks permission to cancel #{build_num} "
                    f"(HTTP {c_status}): {c_resp}"
                )
            else:
                print(
                    f"  [WARN] Failed to cancel Buildkite build #{build_num} "
                    f"(HTTP {c_status}): {c_resp}"
                )

    return cancelled


def main() -> int:
    """CLI entrypoint for fast-fail CI cancellation.

    Returns:
        Exit code 0 so failure hooks do not mask primary CI failure logs.
    """
    parser = argparse.ArgumentParser(
        description=("Fast-Fail CI Cancel: stop sibling GHA runs and Buildkite builds.")
    )
    parser.add_argument(
        "--commit",
        default=os.environ.get("BUILDKITE_COMMIT") or os.environ.get("GITHUB_SHA"),
        help="Git commit SHA to cancel sibling builds for",
    )
    parser.add_argument(
        "--pr-number",
        default=os.environ.get("BUILDKITE_PULL_REQUEST") or os.environ.get("PR_NUMBER"),
        help="Pull request number to scope GHA and Buildkite cancellation",
    )
    parser.add_argument(
        "--head-repo",
        default=os.environ.get("HEAD_REPOSITORY"),
        help="Expected PR head repository full_name (fallback when pull_requests=[])",
    )
    parser.add_argument(
        "--head-branch",
        default=os.environ.get("HEAD_BRANCH") or os.environ.get("GITHUB_HEAD_REF"),
        help="Expected PR head branch name (fallback when pull_requests=[])",
    )
    parser.add_argument(
        "--repo",
        default=os.environ.get("GITHUB_REPOSITORY", "LMCache/LMCache"),
        help="GitHub repository owner/name (default: LMCache/LMCache)",
    )
    parser.add_argument(
        "--org",
        default=os.environ.get("BUILDKITE_ORGANIZATION_SLUG", "lmcache"),
        help="Buildkite organization slug (default: lmcache)",
    )
    parser.add_argument(
        "--current-run-id",
        default=os.environ.get("GITHUB_RUN_ID"),
        help="Current GitHub Actions run ID to exclude from cancellation",
    )
    parser.add_argument(
        "--current-build-id",
        default=os.environ.get("BUILDKITE_BUILD_ID"),
        help="Current Buildkite build ID to exclude from cancellation",
    )
    parser.add_argument(
        "--github-token", help="GitHub token with actions:write permission"
    )
    parser.add_argument(
        "--buildkite-token", help="Buildkite token with write_builds permission"
    )
    parser.add_argument(
        "--no-cancel-gha",
        action="store_true",
        help="Do not cancel GitHub Actions runs",
    )
    parser.add_argument(
        "--no-cancel-bk",
        action="store_true",
        help="Do not cancel Buildkite builds",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print actions without cancelling"
    )
    parser.add_argument(
        "--reason",
        default="Fast-fail: required check failed",
        help="Reason for cancellation",
    )

    args = parser.parse_args()

    if not args.commit:
        print(
            "[Fast-Fail] Error: No commit SHA specified "
            "(--commit or BUILDKITE_COMMIT/GITHUB_SHA).",
            file=sys.stderr,
        )
        return 0

    print("=== Fast-Fail Cancel Triggered ===")
    print(f"Commit: {args.commit}")
    print(f"Reason: {args.reason}")
    print(f"Mode: {'DRY RUN' if args.dry_run else 'LIVE CANCEL'}")

    gh_token = get_token_github(args.github_token)
    bk_token = get_token_buildkite(args.buildkite_token)

    total_gha_cancelled = 0
    total_bk_cancelled = 0

    if not args.no_cancel_gha:
        if gh_token:
            gha_cancelled = cancel_github_actions(
                commit_sha=args.commit,
                repo=args.repo,
                token=gh_token,
                current_run_id=args.current_run_id,
                pr_number=args.pr_number,
                head_repo=args.head_repo,
                head_branch=args.head_branch,
                dry_run=args.dry_run,
                reason=args.reason,
            )
            total_gha_cancelled = len(gha_cancelled)
        else:
            _emit_warning("Skipping GHA cancellation (no GITHUB_TOKEN available).")

    if not args.no_cancel_bk:
        if bk_token:
            bk_cancelled = cancel_buildkite_builds(
                commit_sha=args.commit,
                org=args.org,
                token=bk_token,
                current_build_id=args.current_build_id,
                pr_number=args.pr_number,
                dry_run=args.dry_run,
                reason=args.reason,
            )
            total_bk_cancelled = len(bk_cancelled)
        else:
            _emit_warning(
                "Skipping Buildkite cancellation (no BUILDKITE_API_TOKEN available)."
            )

    print("\n=== Fast-Fail Summary ===")
    print(f"GitHub Actions runs cancelled: {total_gha_cancelled}")
    print(f"Buildkite builds cancelled:    {total_bk_cancelled}")
    print("=========================\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
