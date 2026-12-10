---
name: create-pr
description: Create a draft GitHub pull request from the current branch to the upstream repo, using the repo's PR template
allowed-tools: Bash, Read, Glob, Grep, Agent, mcp__github__create_pull_request
argument-hint: "[base_branch] [--title 'PR title']"
---

# Create Pull Request

Create a draft GitHub pull request from the current branch to the upstream repository.

## Arguments

The request may specify:
- First positional arg: base branch to merge into (default: auto-detect from upstream's default branch)
- `--title 'PR title'`: override the PR title (default: auto-generated from changes)

## Steps

### 1. Gather context

Run these in parallel:

```bash
# Check remotes — identify the fork remote and the upstream remote
git remote -v

# Current branch and tracking info
git branch -vv --contains HEAD

# Untracked/unstaged changes (warn user if dirty)
git status -s

# Default branch of the upstream repo
gh api repos/<UPSTREAM_OWNER>/<UPSTREAM_REPO> --jq '.default_branch'
```

Determine:
- **Fork remote**: the remote pointing to the user's fork (usually `local` or `origin` if the user's fork)
- **Upstream remote**: the remote pointing to the upstream repo (look for the canonical org/repo)
- **Fork owner**: extracted from the fork remote URL (e.g., `alice` from `git@github.com:alice/LMCache.git`)
- **Upstream owner/repo**: extracted from the upstream remote URL
- **Base branch**: from the user request or the upstream repo's default branch

### 2. Check the branch is pushed

Verify the current branch is pushed to the fork remote. If not, warn the user and stop — do NOT push without explicit permission.

### 3. Find and read the PR template

```
Glob pattern: .github/PULL_REQUEST_TEMPLATE.md
Glob pattern: .github/PULL_REQUEST_TEMPLATE/**/*.md
Glob pattern: .github/pull_request_template.md
```

Read the template to understand required sections.

### 4. Analyze changes

```bash
# Commits on this branch vs the base
git log --oneline <upstream_remote>/<base_branch>..HEAD

# Diff stat for summary
git diff <upstream_remote>/<base_branch>..HEAD --stat
```

If there are many commits, also read the full diff to understand the changes:
```bash
git diff <upstream_remote>/<base_branch>..HEAD
```

Read and follow `../pre-pr-check/SKILL.md` with scope `branch`, and address
or report its findings before continuing. A clean agent review does not replace the
submitting human's own line-by-line review.

### 5. Decide whether the PR needs a reviewer explainer

Read and follow `../create-pr-explainer/SKILL.md` to assess the full PR diff.
Use the validated artifact and publication details when generating a guide.
When skipping, record the current head SHA and the reason in the PR description.

### 6. Draft the PR

- **Title**: Use `--title` from arguments if provided. Otherwise, generate a concise title (under 70 chars) summarizing the change.
- **Body**: Fill in the PR template sections based on the changes. Focus on:
  - **Why** the change is needed (motivation, problem being solved)
  - **User-facing changes** (new CLI args, changed behavior, breaking changes)
  - Do NOT enumerate per-file changes — reviewers can read the diff
  - Keep it concise and informative

Show the drafted title and body to the user and ask for confirmation before creating the PR.

### 7. Create the PR

Use an available GitHub integration, or `gh pr create` if no suitable integration
is available. Map the following values to the selected tool's arguments:

- Repository: upstream owner/repo
- Head: `<fork_owner>:<branch_name>`
- Base: the base branch
- Title: the confirmed PR title
- Body: the confirmed PR body
- Draft: enabled (for `gh`, use `--draft`)

### 8. Report

Print the PR URL and the explainer link if generated, or the reason it was skipped.

## Important Notes

- Never push code or create commits — this skill only creates the PR from already-pushed branches.
- Always show the PR title and body to the user for confirmation before creating.
- If the working tree is dirty, warn the user that uncommitted changes won't be included.
- Respect the PR template structure — fill in all sections, use checkboxes where the template has them.
- Always create the PR as a draft. Never mark it ready for review; only the
  submitting human may do that after completing the PR template's self-review
  checklist.
- On every later AI-assisted code update, convert the PR back to draft first,
  then refresh the title, description, and validation evidence for the new head.
  Follow `../create-pr-explainer/SKILL.md` to record whether to refresh, keep,
  or skip the explainer. Never treat an earlier human review as covering later
  AI-generated changes.
