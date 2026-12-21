<!--  Thanks for your contribution to LMCache!  Here are some tips for you:
1. Make sure to read the Contributing Guide before submitting your PR: https://github.com/LMCache/LMCache/blob/dev/CONTRIBUTING.md#submitting-a-pull-request
2. After you open this PR, post the link in #pr-reviews in the LMCache Slack workspace so a reviewer picks it up: https://join.slack.com/t/lmcacheworkspace/shared_invite/zt-3zxjao8h0-lRfBfnLqbALOtLsWn2ITxA
3. If this PR closes another issue, add 'Fixes #<issue number>' somewhere in the PR summary. GitHub will automatically close that issue when this PR gets merged. Alternatively, adding 'Refs #<issue number>' will not close the issue, but help provide the reviewer more context.-->

**What this PR does / why we need it**:

**Special notes for your reviewers**:

**AI-generated PR explainer** (for AI-assisted PRs):
<!-- Follow .claude/skills/create-pr-explainer/SKILL.md. Link the bilingual HTML
attachment and identify the SHA it explains. If the PR is documentation-only
or straightforward to review, give the current head SHA and the reason for
skipping. If keeping a guide from an earlier head, also give the current head
SHA and explain why the cumulative changes did not require a new guide. -->

**If applicable**:

- [ ] this PR contains user facing changes - docs added
- [ ] this PR contains unit tests
- [ ] this PR adds a public class or function, or changes the arguments of an
      existing public function (coding standard Section 4.7) - approved issue or
      design doc: <!-- link; the approver must be a CODEOWNER of the path -->

**CI scope after "Ready for review"**:
<!-- While the PR is a draft, CI runs only the CPU unit tests on Python 3.12.
Clicking "Ready for review" runs Code Quality first, then the CPU unit tests and
CPU device tests on the entries ticked below. A Python or OS group with nothing
ticked runs every entry. Converting the PR back to draft cancels the in-flight
runs, including Buildkite builds. -->

CPU unit tests (**Test**), Python versions:

- [ ] `py3.11`
- [ ] `py3.12`
- [ ] `py3.13`
- [ ] `py3.14`

CPU device tests (**CPU device**), runner OS:

- [ ] `ubuntu-22.04` — also runs the gRPC request-transport legs
- [ ] `macos-latest`

Rust (`rust/raw_block`): these run whenever a raw-block file changes; tick to
run them anyway.

- [ ] `rust` — Rust unit tests and raw-block temp-file tests

<details>
<summary>Before marking ready for review</summary>

- [ ] I reviewed every changed line since the latest update, including generated or
      agent-assisted changes.
- [ ] I ran the relevant local checks and recorded the commands and results above.
- [ ] I confirmed the description matches the final diff and documents any missing coverage
      or compatibility concerns.
- [ ] I confirmed every commit has a DCO `Signed-off-by` trailer.
- [ ] I stated whether AI assistance was used in **Special notes for your reviewers**.
- [ ] If AI assistance was used, this PR is a draft and the explainer section
      records the decision for the current head.
- [ ] If an HTML guide is linked, it gives a reviewer enough context and its
      walkthrough, diagrams, and test rationale still apply to the current diff.

</details>
