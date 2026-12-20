---
name: release-note-formalizer
description: Turn a raw, auto-generated changelog (e.g. GitHub's "What's Changed" / Generate Release Notes output, a flat list of merged PRs, or a git shortlog) into polished, organized release notes grouped by theme. Use this skill whenever the user pastes a list of merged PRs or commits and asks to "organize", "format", "clean up", "write", or "formalize" release notes or a changelog — even if they only say "make this a release note" without specifying how. Also use when the user wants a particular feature or area highlighted at the top of a release.
---

# Release Note Formalizer

Auto-generated changelogs (GitHub's "Generate Release Notes", a flat PR list, or `git shortlog`) are accurate but unreadable: dozens of entries in merge order, prefixed with inconsistent tags, with no sense of what actually matters in the release. This skill turns that raw list into release notes a human can skim in thirty seconds and understand what changed and why it matters.

## Core workflow

1. **Parse every entry.** Read the whole input. Each line is typically `<title> by @<author> in <PR-url>`. Extract the human-readable title and the PR number/URL. Do not drop entries — every PR in the input should land in exactly one section of the output (or be intentionally merged with a near-duplicate; see below).

2. **Infer categories from the content**, not from a fixed template. Common buckets: Features, Bugfixes, Refactoring/Renaming, CI/Build, Docs, Performance, Tests, plus domain-specific groupings that emerge from the data (e.g. a subsystem touched by many PRs deserves its own section). Tag prefixes like `[CI]`, `[Feat]`, `[Bugfix]`, `[Docs]`, `fix:`, `feat:`, `refactor:`, `ci(...)` are strong signals — use them, but read the actual title too, since prefixes are often wrong or missing.

3. **Surface a Highlights section when one theme dominates** or the user names a feature to emphasize. Put it first, under a clear heading, with 3–6 bullets describing the headline change in slightly fuller prose than the other sections. This is the single most valuable transformation — it tells the reader what the release is *about*.

4. **Order sections by reader interest:** Highlights → Features → other domain sections → Bugfixes → Refactoring → CLI/Tooling → Performance → Tests → CI/Build → Docs. Within each section, keep related items adjacent.

5. **Preserve the tail metadata.** Carry through "New Contributors" and the "Full Changelog" comparison link unchanged — they're expected in release notes and easy to lose.

## Formatting rules

- **Always link PR references.** Render each as a markdown link: `([#3740](https://github.com/ORG/REPO/pull/3740))`. Infer the `ORG/REPO` from any full PR URL in the input. If the input only has bare numbers with no URL, fall back to plain `(#3740)` and note that links couldn't be built.
- **Clean the titles.** Strip the redundant leading tag once it's been used to categorize (`[CI] fix cu129 image build` under a "CI / Build" heading becomes `Fix cu129 image build`). Wrap code-like tokens — symbol renames, flags, env vars, file names — in backticks (`` `GPUKVFormat` → `EngineKVFormat` ``).
- **Merge true duplicates.** Auto-generated lists sometimes contain near-identical entries; collapse them into one bullet rather than repeating. (Watch for this — it's a common defect to restate the same PR twice.)
- **Group multi-part PRs.** When several PRs form a series (`1/2`, `2/2`, `1/N`), present them together in one bullet with all their numbers.
- Use `##` for section headings and `-` for bullets. Keep bullets to one line each except in Highlights, where two lines are fine.
- Use a `---` horizontal rule to separate the Highlights block from the categorized sections.

## Output structure

ALWAYS follow this shape:

```markdown
# <Project> <version> Release Notes

## Highlights: <headline theme>
<3–6 fuller bullets, each with PR links>

---

## <Category>
- <clean title> ([#NNNN](url))
...

## New Contributors
@user1, @user2, ... — thank you!

**Full Changelog**: <comparison url unchanged>
```

## Delivery

Produce the result as a markdown (`.md`) file saved to the outputs directory and present it, since release notes are a standalone artifact the user will paste into a GitHub release, CHANGELOG, or announcement — not something they read once in chat. If the user explicitly asks for the text inline, give it inline instead.

## Example

**Input line:**
`[CI] fix CUDA-mismatched nixl_ep in docker images by @deng451e in https://github.com/LMCache/LMCache/pull/3707`

**Output bullet (under a "CI / Build" heading):**
`- Fix CUDA-mismatched `nixl_ep` in docker images ([#3707](https://github.com/LMCache/LMCache/pull/3707))`

## Self-check before delivering

- Did every input PR make it into the output exactly once (or get intentionally merged)?
- Is there a Highlights section if the user asked to emphasize something, or if one theme clearly dominates?
- Are all PR references rendered as working links?
- Are "New Contributors" and "Full Changelog" preserved?
- Are there any accidentally duplicated bullets to collapse?
