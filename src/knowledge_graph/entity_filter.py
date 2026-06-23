"""Entity filtering for knowledge graph SYNTHESIZE pipeline.

Centralizes noise-entity rejection so the same rules apply across
prep / post-extract / expand-nodes / synthesize phases.
"""
import re
from pathlib import Path


# ---------------------------------------------------------------------------
# Hard blocklist — frontmatter values, structural markers, generic words
# ---------------------------------------------------------------------------
ENTITY_BLOCKLIST = frozenset({
    # Wiki pipeline frontmatter status values
    "draft", "active", "vault", "personal", "team", "archived", "inbox",
    # Wiki category values
    "architecture", "pattern", "debugging", "research", "decision",
    "team-management", "code",
    # Korean section headers used by ai-kg generated notes
    "출처 노트", "관련 관계", "관련 관계 (ai-kg 추출)", "원문 발췌",
    "관계", "출처", "요약", "맥락", "결정", "근거",
    # Decision-record / generic structural headers
    "rationale", "context", "summary", "consequences",
    # Tool / source markers
    "graphify", "graphify expand-nodes", "ai-kg expand-nodes",
    "ai-kg-generated", "ai-kg",
    # Boolean / null literals
    "true", "false", "none", "null", "yes", "no",
    # Generic metadata words
    "document", "documents", "type", "status", "tags",
    # Single-digit numeric strings that slip past len check
    "0", "1", "2", "3",
})


# ---------------------------------------------------------------------------
# Short-entity allowlist — genuine domain acronyms that are < 4 chars and would
# otherwise be dropped by the `len < 4` floor. Curated set of known mixed-case /
# edge acronyms that are significant hubs in this vault. The all-caps acronym
# pattern (see `_ACRONYM_RE`) also rescues short tokens; this list covers
# acronyms regardless of digit/letter mix that the user has explicitly approved.
# ---------------------------------------------------------------------------
SHORT_ENTITY_ALLOWLIST = frozenset({
    "ODS", "OM", "BQ", "DG", "DE", "KG", "CDC", "GX", "WIF", "VD",
    "OTP", "PII", "RDB", "WAL", "DAG", "GCS", "IAM", "PK", "FK", "CI", "CD",
})

# All-caps acronym shape: 2-3 chars, starts with an uppercase letter, all
# uppercase alphanumerics (e.g. ODS, OM, BQ, S3, GX). Lets genuine short
# acronyms through the `len < 4` floor without loosening it for noise.
_ACRONYM_RE = re.compile(r"[A-Z][A-Z0-9]{1,2}")


# ---------------------------------------------------------------------------
# Regex-based rejections
# IMPORTANT: dot-leading pattern requires the trailing `\(` so that
# real paths like `.omc`, `.kg`, `.claude` are NOT filtered out — only
# leading-dot method invocations such as `.run(` are rejected.
# ---------------------------------------------------------------------------
BLOCK_PATTERNS = (
    re.compile(r"^-?\d+(\.\d+)?$"),          # pure number (int / float / neg)
    re.compile(r"^\d+(\.\d+)?\s*[%％]$"),    # percentage
    re.compile(r"^\d+\.\d+\s*[-–]"),         # cohesion score: "0.50 - moderately ..."
    re.compile(r"^\d+\s*\("),                # number + paren: "30 (5에서 ..."
    re.compile(r"^\d{4}-\d{2}-\d{2}"),       # ISO date prefix
    re.compile(r"/"),                         # any slash → path-like
    # File extension suffix — but NOT when the whole entity is just a leading-dot
    # identifier like `.omc`, `.kg`, `.claude` (those are real paths, must survive).
    re.compile(r"(?<!^)\.\w{2,5}$"),
    re.compile(r"^\[.*\]$"),                 # wrapped in brackets
    re.compile(r"^[\-•·▶▪◆]\s"),            # bullet-leader noise
    re.compile(r"^[^\w가-힣]+$"),            # pure punctuation
    re.compile(r"^\.\w+\("),                 # leading-dot method call only — protects .omc/.kg/.claude
    re.compile(r"\(\s*\)$"),                 # trailing empty parens → Python function/method name
    re.compile(r"^(Module|Class|Function|Method|Func):\s"),  # labeled code construct
    re.compile(r"^_?COMMUNITY_"),                           # graphify community cluster labels
)


def is_meaningful(entity: str) -> bool:
    """Return True iff `entity` survives the noise filter.

    Combines the 8 original checks from main.run_expand_nodes plus
    blocklist + bullet/punctuation/dot-method rejection.
    """
    if not entity:
        return False
    e = entity.strip()
    if not e:
        return False
    # Whitelist leading-dot path identifiers (e.g. .omc, .kg, .claude, .harness).
    # They look like extensions to the generic filter, but represent real paths
    # and must survive. Allow letters/digits/underscore/hyphen after the dot.
    if re.fullmatch(r"\.[\w-]{2,}", e):
        return True
    if len(e) < 4:
        # Relax the length floor for GENUINE short acronyms only. A bare token
        # passes if EITHER it is an all-caps acronym (2-3 chars, e.g. ODS, OM,
        # BQ, S3, GX) OR it is in the curated SHORT_ENTITY_ALLOWLIST (known
        # mixed/edge acronyms). fullmatch keeps this tight — surrounding /
        # compound forms and Korean short words (전체, 원인) do NOT pass.
        if _ACRONYM_RE.fullmatch(e) or e in SHORT_ENTITY_ALLOWLIST:
            return True
        return False
    if e.lower() in ENTITY_BLOCKLIST:
        return False
    for pat in BLOCK_PATTERNS:
        if pat.search(e):
            return False
    return True


# ---------------------------------------------------------------------------
# SYNTHESIZE overwrite guard
# ---------------------------------------------------------------------------
# Match `user_edited: true` only inside the YAML frontmatter block that
# starts at the very first line of the file (`---\n`) and ends at the next
# `---` line. This avoids body false positives such as code blocks or
# inline mentions of `user_edited: true`.
_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*(?:\n|$)", re.DOTALL)
_USER_EDITED_RE = re.compile(
    r"^\s*user_edited\s*:\s*(true|True|TRUE)\s*$",
    re.MULTILINE,
)


def _is_user_edited(page_path: Path) -> bool:
    """Return True iff ``page_path`` has ``user_edited: true`` in its YAML
    frontmatter.

    Used by SYNTHESIZE to skip overwriting human-modified entity pages.
    Returns False on:

    - non-existent files,
    - read errors,
    - files without leading YAML frontmatter,
    - frontmatter where ``user_edited`` is missing or set to anything
      other than a truthy literal (``true`` / ``True`` / ``TRUE``).
    """
    if not page_path or not page_path.is_file():
        return False
    try:
        text = page_path.read_text(encoding="utf-8")
    except OSError:
        return False
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return False
    fm_body = match.group(1)
    return _USER_EDITED_RE.search(fm_body) is not None


def passes_synthesize_filter(
    entity: str,
    source_files,
    triplet_count: int,
    min_sources: int = 2,
    min_freq: int = 3,
) -> bool:
    """Stricter SYNTHESIZE gate.

    Requires the entity to clear `is_meaningful` AND appear in at least
    `min_sources` distinct source files AND have at least `min_freq` triplets.
    """
    if not is_meaningful(entity):
        return False
    try:
        n_sources = len(source_files)
    except TypeError:
        n_sources = 0
    if n_sources < min_sources:
        return False
    if triplet_count < min_freq:
        return False
    return True


# ---------------------------------------------------------------------------
# Phase 3: Trust score by Wiki source status
# ---------------------------------------------------------------------------
STATUS_TRUST: dict[str, float] = {
    'team': 1.0,
    'vault': 0.8,
    'personal': 0.6,
    'draft': 0.4,
    'inbox': 0.2,
}

_STATUS_LINE_RE = re.compile(
    r"^\s*status\s*:\s*['\"]?([A-Za-z0-9_-]+)['\"]?\s*$",
    re.MULTILINE,
)
_DATE_LINE_RE = re.compile(
    r"^\s*date\s*:\s*['\"]?(\d{4}-\d{2}-\d{2})['\"]?",
    re.MULTILINE,
)


def _read_frontmatter_block(file_path: Path) -> str:
    """Return the YAML frontmatter body (without the --- fences), or ''.

    Lightweight: avoids importing yaml. Returns empty string when the file
    is missing, unreadable, or has no leading frontmatter.
    """
    if not file_path or not file_path.is_file():
        return ''
    try:
        text = file_path.read_text(encoding='utf-8', errors='ignore')
    except OSError:
        return ''
    m = _FRONTMATTER_RE.match(text)
    if not m:
        return ''
    return m.group(1)


# ---------------------------------------------------------------------------
# Source-path / privacy exclusion (single source of truth)
# ---------------------------------------------------------------------------
# Any vault-relative path that startswith one of these prefixes is excluded
# from the ai-kg prose pipeline. Privacy-sensitive dirs (Hiring, Performance,
# 1on1) live here because their notes do NOT carry `kg_exclude: true`, so this
# prefix gate is the ONLY thing keeping them out of the graph (fail-closed).
EXCLUDE_DIR_PREFIXES = (
    'Areas/Team Management/1on1',
    'Areas/Team Management/Hiring',        # privacy — exclude
    'Areas/Team Management/Performance',   # privacy — exclude (NOTE: these notes lack kg_exclude, so prefix is the ONLY gate)
    'Resources/Knowledge/entities',
    'Resources/Knowledge/synthesis',
    'Resources/Knowledge/code-kg',
)   # NOTE: 'Members' intentionally NOT excluded (user decision: keep).


def is_excluded_source(rel_path: str) -> bool:
    """True iff a vault-relative path falls under an excluded prefix."""
    if not rel_path:
        return False
    return any(rel_path.startswith(p) for p in EXCLUDE_DIR_PREFIXES)


# Frontmatter-scoped kg_exclude match. Anchored via _read_frontmatter_block so
# a body mention of `kg_exclude: true` (e.g. in a code block) does NOT trigger.
_KG_EXCLUDE_RE = re.compile(
    r"(?m)^\s*kg_exclude\s*:\s*(?:true|True|TRUE)\s*$",
)


def note_has_kg_exclude(file_path) -> bool:
    """True iff YAML frontmatter sets kg_exclude: true (frontmatter-scoped, body-safe).

    Returns False for missing files, unreadable files, files without leading
    frontmatter, or frontmatter where kg_exclude is absent/falsey.
    """
    if not file_path:
        return False
    fm = _read_frontmatter_block(Path(file_path))
    if not fm:
        return False
    return _KG_EXCLUDE_RE.search(fm) is not None


def _status_from_file(file_path: Path) -> str:
    """Extract `status:` value from frontmatter, lowercased. '' if absent."""
    fm = _read_frontmatter_block(file_path)
    if not fm:
        return ''
    m = _STATUS_LINE_RE.search(fm)
    if not m:
        return ''
    return m.group(1).strip().lower()


def compute_trust_score(source_files, vault_path: Path) -> float:
    """Average trust score across `source_files` based on Wiki status.

    `source_files` is an iterable of vault-relative paths (as stored in
    triplets' `_source_file`). Each file's `status:` frontmatter value is
    mapped via STATUS_TRUST. Files whose status cannot be determined
    contribute the neutral 0.5 default.

    Returns 0.5 when `source_files` is empty (no signal).
    """
    try:
        files = list(source_files)
    except TypeError:
        return 0.5
    if not files:
        return 0.5

    total = 0.0
    for rel in files:
        if not rel or rel == 'inferred':
            total += 0.5
            continue
        full = (vault_path / rel) if vault_path else Path(rel)
        status = _status_from_file(full)
        total += STATUS_TRUST.get(status, 0.5)
    return round(total / len(files), 3)


def extract_latest_source_date(source_files, vault_path: Path) -> str:
    """Return the most recent frontmatter `date:` across `source_files`.

    Returns '' if no date can be read. Keeps frontmatter lean by exposing
    only the latest date (per Phase 3 critic guidance: do not dump full
    per-file dates).
    """
    try:
        files = list(source_files)
    except TypeError:
        return ''
    latest = ''
    for rel in files:
        if not rel or rel == 'inferred':
            continue
        full = (vault_path / rel) if vault_path else Path(rel)
        fm = _read_frontmatter_block(full)
        if not fm:
            continue
        m = _DATE_LINE_RE.search(fm)
        if not m:
            continue
        d = m.group(1)
        if d > latest:
            latest = d
    return latest


def detect_superseded(entity: str, triplets) -> list:
    """Return list of objects from triplets where subject==entity and
    predicate is a supersession marker (`supersedes`, `replaces`, deprecates).

    De-duplicated, original casing preserved.
    """
    if not entity:
        return []
    markers = {'supersedes', 'replaces', 'deprecates', 'supersede', 'replace'}
    seen = []
    seen_lc = set()
    try:
        iterator = iter(triplets)
    except TypeError:
        return []
    for t in iterator:
        if not isinstance(t, dict):
            continue
        subj = (t.get('subject') or '').strip()
        if subj != entity:
            continue
        pred = (t.get('predicate') or '').strip().lower()
        if pred not in markers:
            continue
        obj = (t.get('object') or '').strip()
        if not obj:
            continue
        if obj.lower() in seen_lc:
            continue
        seen.append(obj)
        seen_lc.add(obj.lower())
    return seen
