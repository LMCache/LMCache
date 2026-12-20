---
name: release-message-formalizer
description: Turn release notes, a raw changelog, or a merged-PR list into a short Slack release announcement in the LMCache house format. Use this skill whenever the user asks for a "release message", "release announcement", "announcement post", or "Slack message" for a release — including follow-ups that revise an already-drafted announcement. Distinct from release-note-formalizer, which produces the long-form markdown release notes; this skill produces the ~15-line Slack post that links to them.
---

# Release Message Formalizer

Release notes are for reading; a release announcement is for skimming in a Slack channel. This skill compresses a release into a short post that tells the team what landed, what they have to act on, and where to read more.

## Input

Either the long-form release notes (from `release-note-formalizer`), a raw "What's Changed" PR list, or both. If only a raw PR list is available, categorize it first — mentally or by running the release-note workflow — before compressing.

## Output format

ALWAYS follow this shape. Emoji are Slack shortcodes (`:rocket:`), not Unicode, so they survive pasting:

```
:rocket: <Project> <version> is out!
:<emoji>: <Named section 1>
• <one line>
:<emoji>: <Named section 2>
• <one line>
• <one line>
:wrench: Highlights
• <one line>
• <one line>
• <one line>
• <one line>
• <one line>
Full changelog: <comparison url>
Thanks to our <N> new contributors! :raised_hands:
```

Rules:

- **Two named sections first, then Highlights.** The two leading sections are what the reader must not miss: a headline feature that changes how the system is deployed or operated, and anything requiring action on upgrade. Give each a descriptive title, never a generic one.
- **Pick the leading sections from what the release actually contains.** Do not force a slot — if there is no day-0 model support in this release, do not invent a "New model support" heading; promote the next most consequential theme and say so to the user.
- **Literal `•` bullets.** Use the Unicode bullet character, not `-` or `*`, which Slack reinterprets as list markup on paste. Emoji header lines take no bullet.
- **One line per bullet.** Related items can be joined with a semicolon rather than split into two bullets. Highlights runs 4–6 bullets.
- **No PR numbers.** Slack renders `#4526` as plain text and it adds noise; the changelog link carries the detail.
- **Backtick code-like tokens** — flags, env vars, module and symbol names, workload names.
- **Changelog URL on its own line**, bare, with the thanks line below it. Slack will swallow a following word into the URL if they share a line.
- **Count contributors from the "New Contributors" block** of the source notes.

## Emoji conventions

- `:rocket:` — the title line, always
- `:wrench:` — Highlights, always
- `:card_index_dividers:` — cache/directory/coordinator-level features
- `:sparkles:` — new model support
- `:electric_plug:` — new hardware, device backends, wheels
- `:recycle:` — refactors and renames
- `:boom:` — genuinely breaking changes only

## Breaking vs refactor

Label something breaking only if a user's existing configuration, deployment, or call site stops working. An internal module rename or a removed internal surface is a refactor, however large the diff — file it under `:recycle: Refactor` and keep it out of Highlights unless it is the story of the release. When a bullet does require action on upgrade, say so in the bullet itself.

## Revision loop

Release announcements get edited in-thread by reviewers. When the user pastes back a posted message plus a colleague's correction:

- Apply the correction exactly as given — reviewers know the codebase better than the changelog does.
- Re-check the surrounding structure afterward: a section emptied down to one bullet should have its heading made singular, and a demoted item needs a new home rather than deletion.
- Keep every other line byte-identical unless the change requires otherwise. The user has already read and approved them.

## Delivery

Deliver the message through the message-composition tool as a single variant so it can be copied in one tap, not as a code block in chat. Offer multiple variants only on the first draft, when the register (short and punchy vs. fuller) is still open. After the message, add at most one or two lines of framing — what was cut, a formatting hazard, or an open question about a section choice.

## Self-check before delivering

- Does every leading section correspond to something actually in this release?
- Is anything labeled breaking that is merely internal?
- Are all bullets literal `•`, all emoji shortcodes, and the changelog URL alone on its line?
- Is the contributor count right?
- Would a reader who skims only the first three lines know whether this upgrade affects them?
