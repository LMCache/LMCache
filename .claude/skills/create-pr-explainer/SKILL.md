---
name: create-pr-explainer
description: Decide whether an AI-assisted LMCache pull request needs a bilingual HTML explainer, then generate, validate, publish, or retain it as appropriate. Use when opening a PR or updating it for a new head.
allowed-tools: Bash, Read, Write, Edit, Glob, Grep, Agent
---

# Create PR Explainer

Use the full PR diff to decide whether a reviewer-facing HTML artifact would
help a maintainer understand and review the change without prior project context.
Record the exact head and base SHAs in each published guide so a later update
can reconstruct the diff it explains.

## 1. Gather exact evidence

Record the current head SHA, base ref, commit list, changed files, and full diff.
Read the affected implementations, callers, tests, and relevant architecture or
contribution guidance. For an existing PR, also read its current title, body,
review state, unresolved threads, and validation status.

Do not infer call chains from filenames alone. Trace real symbols, inputs,
outputs, state transitions, ownership, extension points, and failure paths.

## 2. Decide whether to generate, keep, or skip

- **Skip for an easy-to-review PR.** If the PR contains only documentation
  changes, or the description and full diff let a maintainer understand the
  change and its impact in a few minutes, skip the HTML. For example, a local
  rename or a typo fix may qualify. Diff size alone is insufficient because a
  one-line change can affect behavior, compatibility, or risk.
- **Keep an existing guide when its content still applies.** Compare the
  latest PR diff with the diff the linked guide explained. Start from the
  guide's pinned head, not the immediately preceding commit, so the check
  includes all intervening changes. Account for base changes and rebases by
  comparing each head against its corresponding PR base. Check whether the
  guide's walkthrough, diagrams, test rationale, validation claims, and risk
  assessment still apply. Small edits such as correcting a typo outside the
  walkthrough may qualify.
- **Generate or refresh when the PR needs more context.** Generate an initial
  guide for a substantial change, including a PR that grew after an earlier
  skip. Refresh an existing guide if cumulative changes affect what it
  explains or if you cannot verify that it still applies. If the full PR has
  become easy to review, skip generation and remove any obsolete link.

Record the decision in the PR description under **AI-generated PR explainer**.
If you skip, name the latest SHA and explain what makes the PR easy to review.
If you keep the guide, retain the link and its original explained SHA, name the
latest SHA, and describe what changed and why it did not require a new guide.
For example, “The guide explains `<explained SHA>`. No new guide for
`<latest SHA>` because the intervening commits corrected prose and left the
walkthrough, behavior, and tests accurate.” Follow sections 3–7 when generating
or refreshing the HTML. For an update to an existing PR, also follow section 8.

## 3. Build a detailed technical narrative

The explainer is a technical review article, not a decorative summary. Cover:

- the motivation, previous behavior, new behavior, and important alternatives;
- an annotated walkthrough of meaningful code changes with accessible links to
  the exact revision;
- end-to-end call or data flows, including responsibility boundaries, inputs,
  outputs, state transitions, error paths, and independently replaceable parts;
- why every added or changed test is necessary, what regression it protects,
  why it belongs at that level, and what remains uncovered;
- compatibility, performance, rollout or fallback behavior, validation
  evidence, known gaps, risks, and focused reviewer questions;
- a concrete suggested review order for a maintainer without prior context.

Avoid invented detail and say when evidence is unavailable. Do not expose
secrets, credentials, machine-local paths, or links reviewers cannot access.

## 4. Make the explanation visual

For a non-trivial change, normally include at least three substantive visuals:

1. a before/after architecture or behavior view;
2. an end-to-end sequence, call-chain, state-machine, or data-flow view;
3. a responsibility/extension-boundary, test-coverage, or risk view.

Tie every visual to real code and review decisions. Screenshots, stock art, and
decorative graphics do not count. A small or documentation-only change may use
fewer diagrams only when the artifact explains why that is sufficient.

Start with a concrete input from the pinned diff, a test or a recorded trace.
Work out the expected result and the failure a reviewer should be able to
spot. Use the reviewer's question to choose the drawing.

| Review question | Visual |
| --- | --- |
| Where do the bytes or tokens land? | Align input indices with destination slots. Label one item at both ends and show skipped or partial writes. |
| When can another worker read or reuse the buffer? | Give each owner a lane. Place submission, completion, publication and release at the actual transitions. |
| What changes between base and head? | Keep entities in the same positions. Mark the edge, value or responsibility that changes. |
| What does the benchmark establish? | Put matched runs on the same labeled scale. Show units, measurement scope and the measured revisions. |

Give the figure a caption that states the consequence and links to the code
or evidence. Pair color with text, shape or pattern. Check that a reader can
trace the example and identify what changes before reading the surrounding prose.

When motion materially improves a call chain or state transition, add a
lightweight animated or step-through diagram with visible pause, replay, or
step controls. Provide a complete static fallback, respect
`prefers-reduced-motion`, avoid distracting auto-looping, and keep every
essential fact available without animation.

## 5. Put both languages in one offline file

The same HTML file must contain complete English and Chinese explanations with
a visible one-click language switch. Keep both views semantically synchronized
across prose, diagram labels, captions, controls, alt text, code explanations,
test rationale, risks, and reviewer guidance.

Do not create separate language files or rely on browser translation, a server,
a build step, remote fonts, external assets, or an online translation service.
Embed CSS, SVG, and any required JavaScript so the downloaded file works by
itself. Preserve readable static content when JavaScript or motion is disabled.

For a working starting point, copy [the visual starter](assets/guide.html)
outside the repository. Replace its illustrative scatter and both page titles
with the reviewed change. Its language switch shares the diagram geometry
and values across translations. For a meaningful state change, the optional
`data-switch` figure pairs each radio value with a `data-view` panel.
Without scripting, the reader sees both labeled outcomes together.

```bash
review_dir=$(mktemp -d)
cp .agents/skills/create-pr-explainer/assets/guide.html "$review_dir/review.html"
```

## 6. Validate before publication

At minimum:

- parse the HTML and confirm it contains no missing local dependencies;
- open it locally and exercise English/Chinese switching;
- verify responsive layout, keyboard-accessible controls, static fallbacks,
  reduced-motion behavior, and any pause/replay/step controls;
- audit every path, URL, symbol, revision, command, artifact name, and result
  from a reviewer's perspective;
- confirm the explained SHA, title, claims, diagrams, and validation evidence
  match the current head.

For guides built from the starter, run the optional browser check from the
checkout root. Playwright and Chromium are only needed when authoring.

```bash
skill=.agents/skills/create-pr-explainer
uv run --no-project --with 'playwright>=1.50,<2' playwright install --only-shell chromium
uv run --script "$skill/scripts/check_guide.py" "$review_dir/review.html" --screenshots "$review_dir/figures"
```

Open the rendered phone and desktop figures, including the Chinese view.
Inspect arrow endpoints, text overlap and the actual value in each state.
The checker exercises language and scenario controls, offline loading and
static fallbacks. Verify the visual's meaning against the source separately.

Resolve any material mismatch between a linked explainer and the current PR
before requesting review.

## 7. Publish without extra resources

Keep the generated file outside the repository unless the user explicitly asks
to commit it. Upload the single `.html` file and put its attachment link directly
in the PR description. A download-for-local-viewing attachment is acceptable.

Do not post a separate comment, zip a single HTML file, or create or enable
Pages, another repository, a branch, a gist, or any other hosting resource.

## 8. Update an existing PR

For every later AI-assisted code update:

1. move the PR back to Draft before presenting the new code to reviewers;
2. apply the decision in section 2 for the new head;
3. update the PR title, description, and validation evidence for the new head,
   and record the explainer decision in the PR description;
4. leave the human line-by-line review checkbox incomplete; only the submitting
   human may mark that revision Ready for review.

## 9. Report

Report the current head and explainer decision. For a generated or retained
guide, include the explained SHA and published attachment URL. Include the
local artifact path for newly generated HTML. Report validation performed,
known gaps, and confirmation that the PR remains Draft.
