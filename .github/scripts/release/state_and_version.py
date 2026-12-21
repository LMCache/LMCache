# SPDX-License-Identifier: Apache-2.0
"""Release state machine, monotonic version resolution, and manifest tools."""

# Standard
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any
import argparse
import json
import re
import sys

MANIFEST_START = "<!-- RELEASE_MANIFEST_START -->"
MANIFEST_END = "<!-- RELEASE_MANIFEST_END -->"
TAG_RE = re.compile(
    r"^v(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:rc(?P<rc>[1-9]\d*))?$"
)
BASE_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)
BREAKING_TITLE_RE = re.compile(r"^[a-zA-Z]+(?:\([^)]+\))?!:")
BREAKING_BODY_RE = re.compile(r"(?im)^\s*BREAKING[ -]CHANGE\s*:")
HEX_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
MINOR_LABELS = frozenset({"breaking", "release:minor"})


def _pr_triggers_minor(pr: dict[str, Any]) -> str | None:
    """Return a concise reason string if a PR requires a minor version bump.

    Args:
        pr: Pull request dictionary with ``number``, ``title``, ``labels``,
            and optional ``body`` keys.

    Returns:
        Human-readable trigger explanation, or None when patch bump suffices.
    """
    labels = {
        str(lbl).strip().lower() for lbl in pr.get("labels", []) if str(lbl).strip()
    }
    matched_labels = sorted(labels & MINOR_LABELS)
    if matched_labels:
        return f"PR #{pr.get('number', '?')} label={','.join(matched_labels)}"
    title = str(pr.get("title", ""))
    if BREAKING_TITLE_RE.match(title):
        return f"PR #{pr.get('number', '?')} breaking-title"
    body = str(pr.get("body", ""))
    if BREAKING_BODY_RE.search(body):
        return f"PR #{pr.get('number', '?')} BREAKING CHANGE footer"
    return None


def _load_json_file(path: Path) -> dict[str, Any]:
    """Read and parse a UTF-8 JSON object from disk.

    Args:
        path: Path to the JSON file.

    Returns:
        Decoded dictionary from ``path``.

    Raises:
        OSError: If the file cannot be read.
        json.JSONDecodeError: If the file does not contain valid JSON.
    """
    return json.loads(path.read_text(encoding="utf-8"))


class ReleaseState(str, Enum):
    """Lifecycle states persisted in the release manifest."""

    RC_ACTIVE = "RC_ACTIVE"
    STABLE_PUBLISHING = "STABLE_PUBLISHING"
    STABLE_PARTIAL = "STABLE_PARTIAL"
    STABLE_RELEASED = "STABLE_RELEASED"


@dataclass(frozen=True)
class ReleaseTag:
    """Parsed PEP 440 release tag supporting stable and rc tags."""

    major: int
    minor: int
    patch: int
    rc: int | None = None

    @classmethod
    def parse(cls, raw: str) -> "ReleaseTag":
        """Parse an immutable ``vX.Y.Z`` or ``vX.Y.ZrcN`` git tag.

        Args:
            raw: Tag name starting with ``v``.

        Returns:
            Parsed ``ReleaseTag`` instance.

        Raises:
            ValueError: If the tag does not match ``vX.Y.Z`` or ``vX.Y.ZrcN``.
        """
        text = raw.strip()
        match = TAG_RE.fullmatch(text)
        if not match:
            raise ValueError(
                f"Invalid release tag {raw!r}; expected vX.Y.Z or vX.Y.ZrcN"
            )
        rc_str = match.group("rc")
        return cls(
            major=int(match.group("major")),
            minor=int(match.group("minor")),
            patch=int(match.group("patch")),
            rc=int(rc_str) if rc_str is not None else None,
        )

    @classmethod
    def parse_base_version(cls, raw: str) -> "ReleaseTag":
        """Parse a stable target version ``X.Y.Z`` or ``vX.Y.Z``.

        Args:
            raw: Version string without ``rc``, ``.dev``, or ``+local``.

        Returns:
            Parsed stable ``ReleaseTag`` with ``rc=None``.

        Raises:
            ValueError: If the input is not a clean ``X.Y.Z`` stable version.
        """
        text = raw.strip()
        match = BASE_RE.fullmatch(text)
        if not match:
            raise ValueError(
                f"Invalid stable target version {raw!r}; expected X.Y.Z or vX.Y.Z"
            )
        return cls(
            major=int(match.group("major")),
            minor=int(match.group("minor")),
            patch=int(match.group("patch")),
            rc=None,
        )

    @property
    def is_rc(self) -> bool:
        """Return True when this tag represents a release candidate."""
        return self.rc is not None

    @property
    def is_stable(self) -> bool:
        """Return True when this tag represents a final stable release."""
        return self.rc is None

    def base_tuple(self) -> tuple[int, int, int]:
        """Return the ``(major, minor, patch)`` integer tuple."""
        return (self.major, self.minor, self.patch)

    def sort_key(self) -> tuple[int, int, int, int, int]:
        """Return PEP 440 order key where ``X.Y.ZrcN`` precedes ``X.Y.Z``."""
        return (
            self.major,
            self.minor,
            self.patch,
            1 if self.rc is None else 0,
            self.rc or 0,
        )

    def base_str(self) -> str:
        """Return ``X.Y.Z`` without leading ``v`` or ``rc`` suffix."""
        return f"{self.major}.{self.minor}.{self.patch}"

    def version_str(self) -> str:
        """Return PEP 440 version string without leading ``v``."""
        if self.rc is None:
            return self.base_str()
        return f"{self.base_str()}rc{self.rc}"

    def tag_name(self) -> str:
        """Return git tag name prefixed with ``v``."""
        return f"v{self.version_str()}"

    def to_stable(self) -> "ReleaseTag":
        """Return the stable version corresponding to this tag."""
        return ReleaseTag(self.major, self.minor, self.patch, rc=None)

    def with_rc(self, rc_num: int) -> "ReleaseTag":
        """Return an RC tag for this base version.

        Args:
            rc_num: Positive release candidate counter (>= 1).

        Returns:
            ``ReleaseTag`` with ``rc=rc_num``.

        Raises:
            ValueError: If ``rc_num < 1``.
        """
        if rc_num < 1:
            raise ValueError(f"RC number must be >= 1, got {rc_num}")
        return ReleaseTag(self.major, self.minor, self.patch, rc=rc_num)

    def __lt__(self, other: object) -> bool:
        """Compare PEP 440 ordering against another ``ReleaseTag``."""
        if not isinstance(other, ReleaseTag):
            return NotImplemented
        return self.sort_key() < other.sort_key()

    def __le__(self, other: object) -> bool:
        """Compare PEP 440 ordering against another ``ReleaseTag``."""
        if not isinstance(other, ReleaseTag):
            return NotImplemented
        return self.sort_key() <= other.sort_key()

    def __gt__(self, other: object) -> bool:
        """Compare PEP 440 ordering against another ``ReleaseTag``."""
        if not isinstance(other, ReleaseTag):
            return NotImplemented
        return self.sort_key() > other.sort_key()

    def __ge__(self, other: object) -> bool:
        """Compare PEP 440 ordering against another ``ReleaseTag``."""
        if not isinstance(other, ReleaseTag):
            return NotImplemented
        return self.sort_key() >= other.sort_key()


@dataclass(frozen=True)
class ReleaseAnchors:
    """Resolved stable release anchor, active RC tag, and baseline commit SHA."""

    latest_stable: str
    active_rc_tag: str | None
    baseline_sha: str | None


@dataclass(frozen=True)
class VersionResolution:
    """Result of resolving the target version and next RC tag."""

    computed: str
    override: str | None
    resolved: str
    source: str
    next_rc_tag: str
    target_changed: bool
    minor_reasons: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class UnfinishedStableReport:
    """Result of scanning for incomplete or orphaned stable releases."""

    unfinished: bool
    reason: str | None
    release_id: str | None
    version: str | None
    state: str | None
    manifest: dict[str, Any] | None = None


@dataclass(frozen=True)
class ReconcilePlan:
    """Active RC reconciliation status and missing targets."""

    action: str
    active_rc_tag: str | None
    missing_targets: list[str] = field(default_factory=list)
    superseded_tags: list[str] = field(default_factory=list)
    reason: str = ""


@dataclass(frozen=True)
class CyclePlan:
    """Top-level decision emitted by the automated RC cycle planner."""

    decision: str
    should_cut_rc: bool
    latest_stable: str
    target_version: str
    next_rc_tag: str | None
    target_sha: str
    prev_rc_tag: str | None
    version_resolution: VersionResolution | None
    reconcile: ReconcilePlan
    unfinished_stable: UnfinishedStableReport
    reason: str


@dataclass(frozen=True)
class CandidateValidationResult:
    """Validation result for ``promote_stable`` and ``resume_stable``."""

    valid: bool
    action: str
    candidate_rc_tag: str
    target_version: str
    approved_sha: str
    errors: list[str] = field(default_factory=list)


def is_publication_complete(publication_flags: dict[str, Any]) -> bool:
    """Return True iff all required stable publication flags are truthy.

    Args:
        publication_flags: Mapping with ``stable_tag``, ``github_release``,
            ``pypi``, and ``docker_latest`` booleans.

    Returns:
        True when every required publication step succeeded.
    """
    return bool(
        publication_flags.get("stable_tag")
        and publication_flags.get("github_release")
        and publication_flags.get("pypi")
        and publication_flags.get("docker_latest")
    )


def find_lmcache_draft(
    releases: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Return the active LMCache release Draft, ignoring unrelated drafts.

    Matches Draft releases whose body contains ``RELEASE_MANIFEST_START`` or
    whose ``tag_name`` or ``name`` parses as a clean ``vX.Y.Z`` stable tag,
    preventing collisions with sub-project drafts such as ``operator-v*``.

    Args:
        releases: List of GitHub release dictionaries.

    Returns:
        Matching Draft release dictionary, or None if no LMCache draft exists.
    """
    for rel in releases:
        if not rel.get("draft"):
            continue
        body = str(rel.get("body") or "")
        if MANIFEST_START in body:
            return rel
        for candidate in (rel.get("tag_name"), rel.get("name")):
            text = str(candidate or "").strip()
            if not text:
                continue
            try:
                parsed = ReleaseTag.parse(text)
            except ValueError:
                continue
            if parsed.is_stable:
                return rel
    return None


def select_release_anchors(
    releases: list[dict[str, Any]],
    tags: dict[str, str],
) -> ReleaseAnchors:
    """Compute latest published stable release, active RC, and baseline SHA.

    Derives ``latest_stable`` strictly from published non-draft, non-prerelease
    GitHub releases so orphan git tags are detected rather than treated as live,
    and ignores historical RC tags from already-released stable versions.

    Args:
        releases: List of GitHub release dicts with ``tag_name``, ``draft``,
            and ``prerelease``.
        tags: Mapping of git tag name to peeled commit SHA.

    Returns:
        ``ReleaseAnchors`` containing ``latest_stable``, ``active_rc_tag``,
        and ``baseline_sha``.
    """
    stable_rels: list[ReleaseTag] = []
    for rel in releases:
        if rel.get("draft") or rel.get("prerelease"):
            continue
        raw_tag = str(rel.get("tag_name") or "").strip()
        try:
            parsed = ReleaseTag.parse(raw_tag)
        except ValueError:
            continue
        if parsed.is_stable:
            stable_rels.append(parsed)

    latest_tag = max(stable_rels) if stable_rels else ReleaseTag(0, 0, 0)
    latest_stable = latest_tag.tag_name()

    active_rc_candidates: list[ReleaseTag] = []
    for tag_name in tags:
        try:
            parsed = ReleaseTag.parse(tag_name)
        except ValueError:
            continue
        if parsed.is_rc and parsed.to_stable() > latest_tag:
            active_rc_candidates.append(parsed)

    active_rc_tag = (
        max(active_rc_candidates).tag_name() if active_rc_candidates else None
    )
    baseline_sha = tags.get(active_rc_tag) if active_rc_tag else tags.get(latest_stable)
    return ReleaseAnchors(
        latest_stable=latest_stable,
        active_rc_tag=active_rc_tag,
        baseline_sha=baseline_sha,
    )


def resolve_target_version(
    latest_stable: str,
    active_rc_tag: str | None,
    cumulative_prs: list[dict[str, Any]],
    draft_override: str | None = None,
    confirm_downgrade: bool = False,
    existing_rc_tags: list[str] | None = None,
) -> VersionResolution:
    """Resolve the next target version monotonically from cumulative changes.

    Args:
        latest_stable: Latest published stable release tag (e.g. ``v0.5.9``).
        active_rc_tag: Current active RC tag strictly newer than
            ``latest_stable``, or None.
        cumulative_prs: Merged PR dicts since ``latest_stable`` containing
            ``number``, ``title``, ``labels``, and optional ``body``.
        draft_override: Optional explicit target stable override (``X.Y.Z``).
        confirm_downgrade: Explicit confirmation required when ``draft_override``
            is lower than ``active_rc_tag`` base version.
        existing_rc_tags: Known RC tag names to prevent RC counter collisions.

    Returns:
        ``VersionResolution`` with computed/resolved version and next RC tag.

    Raises:
        ValueError: If inputs contain invalid versions or unconfirmed downgrades.
    """
    stable_tag = ReleaseTag.parse(latest_stable)
    if not stable_tag.is_stable:
        raise ValueError(f"latest_stable must be a stable tag, got {latest_stable!r}")

    active_rc = ReleaseTag.parse(active_rc_tag) if active_rc_tag else None
    if active_rc is not None and not active_rc.is_rc:
        raise ValueError(f"active_rc_tag must be an RC tag, got {active_rc_tag!r}")
    active_base = active_rc.to_stable() if active_rc is not None else None

    minor_reasons = [
        reason
        for pr in cumulative_prs
        if (reason := _pr_triggers_minor(pr)) is not None
    ]

    if minor_reasons:
        # Never auto-jump 0.x -> 1.0.0; minor bumps increment minor component.
        computed_tag = ReleaseTag(stable_tag.major, stable_tag.minor + 1, 0)
    else:
        computed_tag = ReleaseTag(
            stable_tag.major, stable_tag.minor, stable_tag.patch + 1
        )

    if active_base is not None and computed_tag < active_base:
        computed_tag = active_base

    override_clean = (draft_override or "").strip() or None
    if override_clean is not None:
        override_tag = ReleaseTag.parse_base_version(override_clean)
        if override_tag <= stable_tag:
            raise ValueError(
                f"Override {override_clean!r} must be greater than "
                f"latest stable {stable_tag.base_str()}"
            )
        if (
            active_base is not None
            and override_tag < active_base
            and not confirm_downgrade
        ):
            raise ValueError(
                f"Override {override_tag.base_str()} downgrades active RC base "
                f"{active_base.base_str()}; explicit confirm_downgrade=True required"
            )
        resolved_tag = override_tag
        source = "explicit_override"
        override_val: str | None = override_tag.base_str()
    else:
        resolved_tag = computed_tag
        source = "automatic"
        override_val = None

    max_rc = 0
    all_rcs: list[str] = list(existing_rc_tags or [])
    if active_rc_tag:
        all_rcs.append(active_rc_tag)
    for raw_rc in all_rcs:
        try:
            parsed = ReleaseTag.parse(raw_rc)
        except ValueError:
            continue
        if parsed.is_rc and parsed.to_stable() == resolved_tag:
            max_rc = max(max_rc, parsed.rc or 0)

    next_rc = resolved_tag.with_rc(max_rc + 1).tag_name()
    target_changed = active_base is not None and active_base != resolved_tag
    return VersionResolution(
        computed=computed_tag.base_str(),
        override=override_val,
        resolved=resolved_tag.base_str(),
        source=source,
        next_rc_tag=next_rc,
        target_changed=target_changed,
        minor_reasons=minor_reasons,
    )


def parse_manifest(text: str | None) -> dict[str, Any] | None:
    """Extract and validate the embedded release manifest JSON if present.

    Args:
        text: Release Markdown body potentially containing manifest markers.

    Returns:
        Parsed manifest dict (schema_version == 1), or None when absent.

    Raises:
        ValueError: If manifest markers are malformed or state is invalid.
    """
    if not text:
        return None
    start_idx = text.find(MANIFEST_START)
    end_idx = text.find(MANIFEST_END)
    if start_idx == -1 and end_idx == -1:
        return None
    if start_idx == -1 or end_idx == -1 or end_idx <= start_idx:
        raise ValueError("Corrupted release manifest markers in release body")
    raw_block = text[start_idx + len(MANIFEST_START) : end_idx].strip()
    if raw_block.startswith("<!--") and raw_block.endswith("-->"):
        raw_block = raw_block[4:-3].strip()
    if raw_block.startswith("```"):
        lines = raw_block.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            raw_block = "\n".join(lines[1:-1]).strip()
    data = json.loads(raw_block)
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError("Unsupported or invalid release manifest schema_version")
    state = data.get("state")
    if state not in {s.value for s in ReleaseState}:
        raise ValueError(f"Unknown release manifest state: {state!r}")
    return data


def render_manifest(manifest: dict[str, Any]) -> str:
    """Render a schema v1 release manifest wrapped in hidden HTML markers.

    Args:
        manifest: Manifest dictionary containing at least ``state``.

    Returns:
        HTML-comment wrapped JSON string bounded by ``RELEASE_MANIFEST`` markers.

    Raises:
        ValueError: If ``manifest["state"]`` is not a valid ``ReleaseState``.
    """
    payload = dict(manifest)
    payload.setdefault("schema_version", 1)
    state = payload.get("state")
    if state not in {s.value for s in ReleaseState}:
        raise ValueError(f"Unknown release manifest state: {state!r}")
    encoded = json.dumps(payload, indent=2, sort_keys=True)
    return f"{MANIFEST_START}\n<!--\n{encoded}\n-->\n{MANIFEST_END}"


def verify_stable_completion(publication_flags: dict[str, Any]) -> str:
    """Return ``STABLE_RELEASED`` iff all required publication steps completed.

    Args:
        publication_flags: Mapping with ``stable_tag``, ``github_release``,
            ``pypi``, and ``docker_latest`` booleans.

    Returns:
        ``ReleaseState.STABLE_RELEASED.value`` when complete, otherwise
        ``ReleaseState.STABLE_PARTIAL.value``.
    """
    return (
        ReleaseState.STABLE_RELEASED.value
        if is_publication_complete(publication_flags)
        else ReleaseState.STABLE_PARTIAL.value
    )


def _is_incomplete_released_manifest(manifest: dict[str, Any]) -> bool:
    """Return True if a ``STABLE_RELEASED`` manifest has incomplete flags."""
    if manifest.get("state") != ReleaseState.STABLE_RELEASED.value:
        return False
    pub = dict(manifest.get("publication") or {})
    pub.setdefault("pypi", True)
    return not is_publication_complete(pub)


def detect_unfinished_stable(
    draft_release: dict[str, Any] | None,
    published_stable: dict[str, Any] | None,
    tags: dict[str, str],
    latest_stable: str,
    registries: dict[str, Any] | None = None,
) -> UnfinishedStableReport:
    """Detect unfinished stable publications across Draft, Published, tags, and PyPI.

    Args:
        draft_release: Active Draft release dict, or None.
        published_stable: Latest published stable release dict, or None.
        tags: Mapping of git tag name to commit SHA.
        latest_stable: Latest published stable release tag name.
        registries: Optional mapping of registry name to published version lists.

    Returns:
        ``UnfinishedStableReport`` describing any unfinished or orphan stable state.

    Raises:
        ValueError: If ``latest_stable`` or an embedded manifest is malformed.
    """
    latest_tag = ReleaseTag.parse(latest_stable)

    for rel_label, rel in (
        ("draft", draft_release),
        ("published_stable", published_stable),
    ):
        if not rel:
            continue
        manifest = parse_manifest(rel.get("body"))
        if not manifest:
            continue
        state = manifest.get("state")
        if state in {
            ReleaseState.STABLE_PUBLISHING.value,
            ReleaseState.STABLE_PARTIAL.value,
        }:
            return UnfinishedStableReport(
                unfinished=True,
                reason=(
                    f"{rel_label} release manifest is in state {state} "
                    f"for v{manifest.get('version')}"
                ),
                release_id=str(manifest.get("release_id") or rel.get("id") or ""),
                version=manifest.get("version"),
                state=state,
                manifest=manifest,
            )
        if _is_incomplete_released_manifest(manifest):
            return UnfinishedStableReport(
                unfinished=True,
                reason=(
                    f"{rel_label} manifest marked STABLE_RELEASED but "
                    "publication flags are incomplete"
                ),
                release_id=str(manifest.get("release_id") or rel.get("id") or ""),
                version=manifest.get("version"),
                state=ReleaseState.STABLE_PARTIAL.value,
                manifest=manifest,
            )

    published_tag_name = (
        str(published_stable.get("tag_name")) if published_stable else None
    )
    for tag_name in sorted(tags):
        try:
            parsed = ReleaseTag.parse(tag_name)
        except ValueError:
            continue
        if not parsed.is_stable or parsed <= latest_tag:
            continue
        if tag_name != published_tag_name:
            return UnfinishedStableReport(
                unfinished=True,
                reason=(
                    f"Orphan stable tag {tag_name} exists at {tags[tag_name][:12]} "
                    "without a matching published GitHub release"
                ),
                release_id=str((draft_release or {}).get("id") or ""),
                version=parsed.base_str(),
                state=ReleaseState.STABLE_PARTIAL.value,
                manifest=parse_manifest((draft_release or {}).get("body")),
            )

    for reg_name, versions in (registries or {}).items():
        for raw_ver in versions or []:
            try:
                reg_tag = ReleaseTag.parse_base_version(str(raw_ver))
            except ValueError:
                continue
            if reg_tag > latest_tag:
                return UnfinishedStableReport(
                    unfinished=True,
                    reason=(
                        f"Registry {reg_name} already has stable {reg_tag.base_str()} "
                        f"while GitHub latest stable is {latest_tag.base_str()}"
                    ),
                    release_id=str((draft_release or {}).get("id") or ""),
                    version=reg_tag.base_str(),
                    state=ReleaseState.STABLE_PARTIAL.value,
                    manifest=parse_manifest((draft_release or {}).get("body")),
                )

    return UnfinishedStableReport(
        unfinished=False,
        reason=None,
        release_id=None,
        version=None,
        state=None,
        manifest=None,
    )


def reconcile_active_rc(
    active_rc_tag: str | None,
    active_rc_sha: str | None,
    rc_tag_sha: str | None,
    pre_release_exists: bool,
    pypi_published: bool,
    docker_published: bool,
    older_rc_tags: list[str] | None = None,
    retry_count: int = 0,
    max_retries: int = 3,
) -> ReconcilePlan:
    """Inspect only the active RC for missing targets; older RCs stay superseded.

    Args:
        active_rc_tag: Active RC tag name, or None.
        active_rc_sha: Expected commit SHA recorded for the active RC.
        rc_tag_sha: Resolved git commit SHA for ``active_rc_tag``.
        pre_release_exists: Whether the GitHub pre-release exists.
        pypi_published: Whether PyPI has the active RC artifacts.
        docker_published: Whether Docker Hub has the active RC manifest.
        older_rc_tags: Older RC tag names marked superseded.
        retry_count: Number of prior reconcile attempts for ``active_rc_tag``.
        max_retries: Threshold at which to alert rather than retry.

    Returns:
        ``ReconcilePlan`` indicating ``NONE``, ``RETRY_ACTIVE_RC``,
        ``ALERT_MAX_RETRIES``, or ``HARD_FAIL_SHA_CONFLICT``.
    """
    superseded = sorted(older_rc_tags or [])
    if not active_rc_tag:
        return ReconcilePlan(
            action="NONE",
            active_rc_tag=None,
            superseded_tags=superseded,
            reason="No active RC to reconcile.",
        )

    if active_rc_sha and rc_tag_sha:
        if active_rc_sha.lower() != rc_tag_sha.lower():
            return ReconcilePlan(
                action="HARD_FAIL_SHA_CONFLICT",
                active_rc_tag=active_rc_tag,
                superseded_tags=superseded,
                reason=(
                    f"Active RC tag {active_rc_tag} resolves to {rc_tag_sha}, "
                    f"expected {active_rc_sha}"
                ),
            )

    missing: list[str] = []
    if not pre_release_exists:
        missing.append("prerelease")
    if not pypi_published:
        missing.append("pypi")
    if not docker_published:
        missing.append("docker")

    if not missing:
        return ReconcilePlan(
            action="NONE",
            active_rc_tag=active_rc_tag,
            superseded_tags=superseded,
            reason="Active RC artifacts are complete.",
        )

    if retry_count >= max_retries:
        return ReconcilePlan(
            action="ALERT_MAX_RETRIES",
            active_rc_tag=active_rc_tag,
            missing_targets=missing,
            superseded_tags=superseded,
            reason=(
                f"Active RC {active_rc_tag} missing {missing} reached "
                f"max_retries={max_retries}"
            ),
        )

    return ReconcilePlan(
        action="RETRY_ACTIVE_RC",
        active_rc_tag=active_rc_tag,
        missing_targets=missing,
        superseded_tags=superseded,
        reason=f"Missing targets on active RC {active_rc_tag}: {missing}",
    )


def _collect_rc_tags(tags: dict[str, str]) -> list[str]:
    """Return all valid RC tag names present in ``tags``."""
    rc_tags: list[str] = []
    for name in tags:
        try:
            if ReleaseTag.parse(name).is_rc:
                rc_tags.append(name)
        except ValueError:
            continue
    return rc_tags


def _make_cycle_plan(
    *,
    decision: str,
    should_cut_rc: bool,
    latest_stable: str,
    target_version: str,
    next_rc_tag: str | None,
    target_sha: str,
    prev_rc_tag: str | None,
    version_resolution: VersionResolution | None,
    reconcile: ReconcilePlan,
    unfinished_stable: UnfinishedStableReport,
    reason: str,
) -> CyclePlan:
    """Construct a ``CyclePlan`` with explicit decision and reason."""
    return CyclePlan(
        decision=decision,
        should_cut_rc=should_cut_rc,
        latest_stable=latest_stable,
        target_version=target_version,
        next_rc_tag=next_rc_tag,
        target_sha=target_sha,
        prev_rc_tag=prev_rc_tag,
        version_resolution=version_resolution,
        reconcile=reconcile,
        unfinished_stable=unfinished_stable,
        reason=reason,
    )


def plan_rc_cycle(
    *,
    latest_stable: str,
    dev_head_sha: str,
    active_rc_tag: str | None,
    active_rc_sha: str | None,
    cumulative_prs: list[dict[str, Any]],
    tags: dict[str, str],
    draft_release: dict[str, Any] | None = None,
    published_stable: dict[str, Any] | None = None,
    registries: dict[str, Any] | None = None,
    draft_override: str | None = None,
    confirm_downgrade: bool = False,
    frozen: bool = False,
    pre_release_exists: bool = True,
    pypi_published: bool = True,
    docker_published: bool = True,
    retry_count: int = 0,
    max_retries: int = 3,
    explicit_regeneration: bool = False,
) -> CyclePlan:
    """Compute the deterministic action plan for an automated RC cycle.

    Evaluates unfinished stable publications, active RC reconciliation,
    monotonic target version resolution, freeze/skip state, and commit changes.

    Returns:
        ``CyclePlan`` describing whether to hold, skip, freeze, or cut RC.

    Raises:
        ValueError: If version resolution inputs or manifest JSON are invalid.
    """
    unfinished = detect_unfinished_stable(
        draft_release=draft_release,
        published_stable=published_stable,
        tags=tags,
        latest_stable=latest_stable,
        registries=registries,
    )
    if unfinished.unfinished:
        return _make_cycle_plan(
            decision="HOLD_STABLE_RECOVERY",
            should_cut_rc=False,
            latest_stable=latest_stable,
            target_version=unfinished.version or latest_stable.lstrip("v"),
            next_rc_tag=None,
            target_sha=dev_head_sha,
            prev_rc_tag=active_rc_tag,
            version_resolution=None,
            reconcile=ReconcilePlan(action="NONE", active_rc_tag=active_rc_tag),
            unfinished_stable=unfinished,
            reason=unfinished.reason or "Unfinished stable release requires recovery.",
        )

    all_rc_tags = _collect_rc_tags(tags)
    reconcile = reconcile_active_rc(
        active_rc_tag=active_rc_tag,
        active_rc_sha=active_rc_sha,
        rc_tag_sha=tags.get(active_rc_tag) if active_rc_tag else None,
        pre_release_exists=pre_release_exists,
        pypi_published=pypi_published,
        docker_published=docker_published,
        older_rc_tags=[t for t in all_rc_tags if t != active_rc_tag],
        retry_count=retry_count,
        max_retries=max_retries,
    )
    if reconcile.action == "HARD_FAIL_SHA_CONFLICT":
        target_ver = (
            ReleaseTag.parse(active_rc_tag).base_str()
            if active_rc_tag
            else latest_stable.lstrip("v")
        )
        return _make_cycle_plan(
            decision="HARD_FAIL_RC_SHA_CONFLICT",
            should_cut_rc=False,
            latest_stable=latest_stable,
            target_version=target_ver,
            next_rc_tag=None,
            target_sha=dev_head_sha,
            prev_rc_tag=active_rc_tag,
            version_resolution=None,
            reconcile=reconcile,
            unfinished_stable=unfinished,
            reason=reconcile.reason,
        )

    ver = resolve_target_version(
        latest_stable=latest_stable,
        active_rc_tag=active_rc_tag,
        cumulative_prs=cumulative_prs,
        draft_override=draft_override,
        confirm_downgrade=confirm_downgrade,
        existing_rc_tags=all_rc_tags,
    )
    baseline_sha = active_rc_sha or tags.get(latest_stable)
    if frozen:
        return _make_cycle_plan(
            decision="FROZEN",
            should_cut_rc=False,
            latest_stable=latest_stable,
            target_version=ver.resolved,
            next_rc_tag=None,
            target_sha=baseline_sha or dev_head_sha,
            prev_rc_tag=active_rc_tag,
            version_resolution=ver,
            reconcile=reconcile,
            unfinished_stable=unfinished,
            reason="Draft RELEASE_CONTROL has Freeze automatic RC generation enabled.",
        )

    new_commits = baseline_sha is None or (dev_head_sha.lower() != baseline_sha.lower())
    if not (new_commits or ver.target_changed or explicit_regeneration):
        return _make_cycle_plan(
            decision="SKIP_NO_CHANGES",
            should_cut_rc=False,
            latest_stable=latest_stable,
            target_version=ver.resolved,
            next_rc_tag=None,
            target_sha=dev_head_sha,
            prev_rc_tag=active_rc_tag,
            version_resolution=ver,
            reconcile=reconcile,
            unfinished_stable=unfinished,
            reason=(
                "No new commits since active baseline and target version is unchanged."
            ),
        )

    return _make_cycle_plan(
        decision="CUT_RC",
        should_cut_rc=True,
        latest_stable=latest_stable,
        target_version=ver.resolved,
        next_rc_tag=ver.next_rc_tag,
        target_sha=dev_head_sha,
        prev_rc_tag=active_rc_tag,
        version_resolution=ver,
        reconcile=reconcile,
        unfinished_stable=unfinished,
        reason=(
            f"Cutting {ver.next_rc_tag} at {dev_head_sha[:12]} "
            f"(version source: {ver.source})."
        ),
    )


def _validate_promote_manifest(
    *,
    rc_tag: ReleaseTag,
    candidate_rc_tag: str,
    approved_norm: str,
    stable_latest: ReleaseTag,
    manifest: dict[str, Any] | None,
    newest_rc_tag: str | None,
) -> list[str]:
    """Validate ``promote_stable``-specific manifest and newest-RC constraints."""
    errors: list[str] = []
    target_ver = rc_tag.base_str()
    if rc_tag.to_stable() <= stable_latest:
        errors.append(
            f"Target version {target_ver} must be greater than "
            f"latest stable {stable_latest.base_str()}"
        )
    if newest_rc_tag and candidate_rc_tag != newest_rc_tag:
        errors.append(
            f"Candidate {candidate_rc_tag} is not the newest RC tag "
            f"({newest_rc_tag}); promote the latest RC or cut a new one"
        )
    if manifest is None:
        errors.append("promote_stable requires a valid Draft release manifest")
        return errors

    manifest_ver = str(manifest.get("version") or "").strip()
    if manifest_ver != target_ver:
        errors.append(
            f"Manifest version {manifest_ver!r} does not match "
            f"candidate version {target_ver!r}"
        )
    cand_info = manifest.get("candidate") or {}
    cand_tag = str(cand_info.get("tag") or "").strip()
    cand_sha = str(cand_info.get("source_sha") or "").strip().lower()
    if not cand_tag or cand_tag != candidate_rc_tag:
        errors.append(
            f"Stale candidate: Draft manifest points to {cand_tag!r}, "
            f"not requested {candidate_rc_tag!r}; re-approve current candidate"
        )
    if not cand_sha or cand_sha != approved_norm:
        errors.append(
            f"Stale candidate SHA: Draft manifest source_sha {cand_sha!r} "
            f"does not match approved_sha {approved_norm!r}"
        )
    return errors


def _validate_resume_manifest(
    *,
    rc_tag: ReleaseTag,
    candidate_rc_tag: str,
    approved_norm: str,
    stable_latest: ReleaseTag,
    existing_stable_tag_sha: str | None,
    manifest: dict[str, Any] | None,
) -> list[str]:
    """Validate ``resume_stable``-specific manifest or orphan-tag constraints."""
    errors: list[str] = []
    target_ver = rc_tag.base_str()
    if not manifest:
        orphan_recovery = (
            existing_stable_tag_sha is not None
            and existing_stable_tag_sha.strip().lower() == approved_norm
            and rc_tag.to_stable() > stable_latest
        )
        if not orphan_recovery:
            errors.append(
                "resume_stable requires an existing release manifest or "
                "matching orphan stable tag at approved_sha"
            )
        return errors

    state = manifest.get("state")
    if state not in {
        ReleaseState.STABLE_PUBLISHING.value,
        ReleaseState.STABLE_PARTIAL.value,
    } and not _is_incomplete_released_manifest(manifest):
        errors.append(
            "resume_stable requires STABLE_PUBLISHING, STABLE_PARTIAL, "
            f"or incomplete STABLE_RELEASED, got {state!r}"
        )
    if manifest.get("version") != target_ver:
        errors.append(
            f"Manifest version {manifest.get('version')!r} does not match "
            f"candidate version {target_ver!r}"
        )
    cand_info = manifest.get("candidate") or {}
    cand_tag = str(cand_info.get("tag") or "").strip()
    cand_source_sha = str(cand_info.get("source_sha") or "").strip().lower()
    cand_approved_sha = str(cand_info.get("approved_sha") or "").strip().lower()
    if not cand_tag or cand_tag != candidate_rc_tag:
        errors.append(
            f"Manifest candidate.tag {cand_tag!r} does not match "
            f"requested candidate {candidate_rc_tag!r}"
        )
    if not cand_source_sha or cand_source_sha != approved_norm:
        errors.append(
            f"Manifest candidate.source_sha {cand_source_sha!r} mismatch: "
            f"{approved_norm!r}"
        )
    if cand_approved_sha != approved_norm:
        errors.append(
            f"Manifest approved_sha {cand_approved_sha!r} mismatch: {approved_norm!r}"
        )
    if rc_tag.to_stable() < stable_latest:
        errors.append(
            f"Cannot resume version {target_ver} older than "
            f"latest stable {stable_latest.base_str()}"
        )
    return errors


def validate_promotion_candidate(
    *,
    action: str,
    candidate_rc_tag: str,
    approved_sha: str,
    rc_tag_sha: str | None,
    draft_target_version: str | None,
    latest_stable: str,
    trusted_branch_contains_sha: bool,
    existing_stable_tag_sha: str | None = None,
    manifest: dict[str, Any] | None = None,
    revoked_candidates: list[str] | None = None,
    newest_rc_tag: str | None = None,
) -> CandidateValidationResult:
    """Validate candidate RC tag, Draft match, branch ancestry, and SHA integrity.

    Args:
        action: ``promote_stable`` or ``resume_stable``.
        candidate_rc_tag: Candidate RC tag name (``vX.Y.ZrcN``).
        approved_sha: 40-char hex commit SHA approved by the maintainer.
        rc_tag_sha: Resolved git commit SHA for ``candidate_rc_tag``.
        draft_target_version: Target version on Draft/Published release, or None.
        latest_stable: Latest published stable release tag name.
        trusted_branch_contains_sha: Whether ``approved_sha`` descends into dev.
        existing_stable_tag_sha: Commit SHA if stable tag already exists.
        manifest: Existing release manifest dict, or None.
        revoked_candidates: List of revoked RC tag names.
        newest_rc_tag: Newest active RC tag name; required to match on promote.

    Returns:
        ``CandidateValidationResult`` with ``valid`` flag and any ``errors``.

    Raises:
        ValueError: If ``latest_stable`` is not a valid release tag.
    """
    errors: list[str] = []
    if action not in {"promote_stable", "resume_stable"}:
        errors.append(f"Unsupported promotion action {action!r}")

    approved_norm = approved_sha.strip().lower()
    if not HEX_SHA_RE.fullmatch(approved_norm):
        errors.append(
            f"approved_sha must be a 40-char lowercase hex SHA, got {approved_sha!r}"
        )

    try:
        rc_tag = ReleaseTag.parse(candidate_rc_tag)
    except ValueError as exc:
        return CandidateValidationResult(
            valid=False,
            action=action,
            candidate_rc_tag=candidate_rc_tag,
            target_version="",
            approved_sha=approved_norm,
            errors=errors + [str(exc)],
        )

    if not rc_tag.is_rc:
        errors.append(
            f"candidate_rc_tag must be an RC tag (vX.Y.ZrcN), got {candidate_rc_tag!r}"
        )

    target_ver = rc_tag.base_str()
    stable_latest = ReleaseTag.parse(latest_stable)

    if not rc_tag_sha:
        errors.append(f"Candidate RC tag {candidate_rc_tag} does not exist in git")
    elif rc_tag_sha.strip().lower() != approved_norm:
        errors.append(
            f"SHA mismatch: candidate tag {candidate_rc_tag} points to "
            f"{rc_tag_sha}, expected {approved_norm}"
        )

    if not trusted_branch_contains_sha:
        errors.append(f"Approved SHA {approved_norm} is not in trusted branch history")

    if candidate_rc_tag in set(revoked_candidates or []):
        errors.append(f"Candidate {candidate_rc_tag} has been revoked")

    if draft_target_version:
        try:
            draft_base = ReleaseTag.parse_base_version(draft_target_version)
            if draft_base != rc_tag.to_stable():
                errors.append(
                    f"Candidate {candidate_rc_tag} does not match Draft target "
                    f"{draft_base.base_str()}"
                )
        except ValueError as exc:
            errors.append(str(exc))
    elif action == "promote_stable":
        errors.append("Missing Draft target version for promote_stable")

    if existing_stable_tag_sha is not None:
        if existing_stable_tag_sha.strip().lower() != approved_norm:
            errors.append(
                f"Immutable stable tag v{target_ver} already exists at "
                f"{existing_stable_tag_sha}, conflicting with {approved_norm}"
            )

    if action == "promote_stable":
        errors.extend(
            _validate_promote_manifest(
                rc_tag=rc_tag,
                candidate_rc_tag=candidate_rc_tag,
                approved_norm=approved_norm,
                stable_latest=stable_latest,
                manifest=manifest,
                newest_rc_tag=newest_rc_tag,
            )
        )
    elif action == "resume_stable":
        errors.extend(
            _validate_resume_manifest(
                rc_tag=rc_tag,
                candidate_rc_tag=candidate_rc_tag,
                approved_norm=approved_norm,
                stable_latest=stable_latest,
                existing_stable_tag_sha=existing_stable_tag_sha,
                manifest=manifest,
            )
        )

    return CandidateValidationResult(
        valid=len(errors) == 0,
        action=action,
        candidate_rc_tag=candidate_rc_tag,
        target_version=target_ver,
        approved_sha=approved_norm,
        errors=errors,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for release cycle planning and candidate validation.

    Args:
        argv: Optional argument list overriding ``sys.argv[1:]``.

    Returns:
        Zero on valid plan/candidate, non-zero on validation or SHA conflict.

    Raises:
        OSError: If the JSON input file cannot be read.
        json.JSONDecodeError: If the JSON input file is malformed.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="Compute RC cycle plan from JSON state.")
    p_plan.add_argument("--input", type=Path, required=True)

    p_val = sub.add_parser("validate-candidate", help="Validate promotion candidate.")
    p_val.add_argument("--input", type=Path, required=True)

    args = parser.parse_args(argv)
    payload = _load_json_file(args.input)

    if args.cmd == "plan":
        result = plan_rc_cycle(**payload)
        print(json.dumps(asdict(result), indent=2))
        return 1 if result.decision.startswith("HARD_FAIL") else 0

    val_result = validate_promotion_candidate(**payload)
    print(json.dumps(asdict(val_result), indent=2))
    return 0 if val_result.valid else 1


if __name__ == "__main__":
    sys.exit(main())
